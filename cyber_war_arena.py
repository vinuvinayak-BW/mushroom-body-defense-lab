"""Offline Red-vs-Blue campaign and adaptive APL feedback firewall.

All campaign actions operate on copied models and synthetic feature vectors;
the arena never sends traffic or changes the saved model or live dashboard model.
"""

from __future__ import annotations

import copy
import time
from collections import deque
from typing import Iterator

import numpy as np
import torch

from train_mushroom_body import DrosophilaMushroomBody


class APLPoisonFirewall:
    """Burst similarity filter plus adaptive sliding-window centroid drift monitor."""

    def __init__(
        self,
        hidden_dim: int,
        window_seconds: float = 60.0,
        similarity_threshold: float = 0.85,
        max_similar_updates: int = 3,
        drift_window_seconds: float = 3600.0,
        centroid_similarity_threshold: float = 0.70,
        centroid_drift_threshold: float = 0.18,
        drift_min_updates: int = 8,
        reference_adaptation: float = 0.01,
    ):
        self.hidden_dim = int(hidden_dim)
        self.window_seconds = float(window_seconds)
        self.similarity_threshold = float(similarity_threshold)
        self.max_similar_updates = int(max_similar_updates)
        self.drift_window_seconds = float(drift_window_seconds)
        self.centroid_similarity_threshold = float(centroid_similarity_threshold)
        self.centroid_drift_threshold = float(centroid_drift_threshold)
        self.drift_min_updates = int(drift_min_updates)
        self.reference_adaptation = float(reference_adaptation)

        self.recent_false_updates: list[tuple[float, frozenset[int]]] = []
        self.centroid_history: deque[tuple[float, np.ndarray]] = deque()
        self.centroid_scores: deque[tuple[float, float]] = deque()
        self.reference_centroid: np.ndarray | None = None
        self.centroid_drift = 0.0
        self.last_centroid_similarity = 0.0
        self.last_centroid_matches = 0
        self.quarantined = False
        self.blocked_updates = 0
        self.alert = ""

    @staticmethod
    def _jaccard(left: frozenset[int], right: frozenset[int]) -> float:
        union = left | right
        return len(left & right) / len(union) if union else 1.0

    @staticmethod
    def _cosine(left: np.ndarray, right: np.ndarray) -> float:
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        return float(np.dot(left, right) / denom) if denom else 1.0

    def _prune(self, now: float) -> None:
        self.recent_false_updates = [
            (stamp, cells) for stamp, cells in self.recent_false_updates
            if now - stamp <= self.window_seconds
        ]
        while self.centroid_history and now - self.centroid_history[0][0] > self.drift_window_seconds:
            self.centroid_history.popleft()
        while self.centroid_scores and now - self.centroid_scores[0][0] > self.drift_window_seconds:
            self.centroid_scores.popleft()

    def _vector(self, active_indices: torch.Tensor | list[int]) -> tuple[frozenset[int], np.ndarray]:
        cells = frozenset(int(index) for index in torch.as_tensor(active_indices).cpu().tolist())
        if any(index < 0 or index >= self.hidden_dim for index in cells):
            raise IndexError("APL received a Kenyon Cell index outside the hidden layer.")
        vector = np.zeros(self.hidden_dim, dtype=np.float32)
        if cells:
            vector[list(cells)] = 1.0
        return cells, vector

    def submit_false_alarm(
        self, active_indices: torch.Tensor | list[int], now: float | None = None
    ) -> tuple[bool, int, float]:
        """Allow or quarantine a negative-dopamine update and update centroid state."""
        timestamp = time.monotonic() if now is None else float(now)
        self._prune(timestamp)
        cells, vector = self._vector(active_indices)
        jaccards = [self._jaccard(cells, previous) for _, previous in self.recent_false_updates]
        similar_count = sum(score >= self.similarity_threshold for score in jaccards)
        burst_similarity = max(jaccards, default=0.0)

        if self.centroid_history:
            prior = np.mean([sample for _, sample in self.centroid_history], axis=0)
            centroid_similarity = self._cosine(vector, prior)
            candidate_history = [sample for _, sample in self.centroid_history]
            candidate_history.append(vector)
            candidate_centroid = np.mean(candidate_history[-32:], axis=0)
            if self.reference_centroid is None:
                self.reference_centroid = prior.copy()
            self.centroid_drift = 1.0 - self._cosine(candidate_centroid, self.reference_centroid)
        else:
            centroid_similarity = 0.0
            candidate_centroid = vector.copy()
            self.centroid_drift = 0.0

        self.last_centroid_similarity = centroid_similarity
        high_centroid_matches = sum(
            score >= self.centroid_similarity_threshold for _, score in self.centroid_scores
        ) + int(centroid_similarity >= self.centroid_similarity_threshold)
        self.last_centroid_matches = high_centroid_matches

        if self.quarantined:
            self.blocked_updates += 1
            return False, similar_count, max(burst_similarity, centroid_similarity)

        burst_trigger = similar_count >= self.max_similar_updates
        drift_trigger = (
            len(self.centroid_history) >= self.drift_min_updates - 1
            and high_centroid_matches >= self.drift_min_updates
            and centroid_similarity >= self.centroid_similarity_threshold
        ) or (
            len(self.centroid_history) >= self.drift_min_updates
            and self.centroid_drift >= self.centroid_drift_threshold
            and centroid_similarity >= self.centroid_similarity_threshold * 0.8
        )
        if burst_trigger or drift_trigger:
            self.quarantined = True
            self.blocked_updates += 1
            if burst_trigger:
                self.alert = (
                    f"Burst quarantine: {similar_count} highly similar -Dopamine updates "
                    f"in {self.window_seconds:.0f}s (Jaccard {burst_similarity:.0%})."
                )
            else:
                self.alert = (
                    f"Centroid drift quarantine: {high_centroid_matches} correlated updates "
                    f"in {self.drift_window_seconds / 60:.0f}m; drift {self.centroid_drift:.0%}, "
                    f"centroid similarity {centroid_similarity:.0%}."
                )
            return False, similar_count, max(burst_similarity, centroid_similarity)

        self.recent_false_updates.append((timestamp, cells))
        self.centroid_history.append((timestamp, vector))
        self.centroid_scores.append((timestamp, centroid_similarity))
        if self.reference_centroid is None:
            self.reference_centroid = vector.copy()
        else:
            alpha = self.reference_adaptation
            self.reference_centroid = (1.0 - alpha) * self.reference_centroid + alpha * vector
        return True, similar_count, max(burst_similarity, centroid_similarity)

    def reset(self) -> None:
        self.recent_false_updates.clear()
        self.centroid_history.clear()
        self.centroid_scores.clear()
        self.reference_centroid = None
        self.centroid_drift = 0.0
        self.last_centroid_similarity = 0.0
        self.last_centroid_matches = 0
        self.quarantined = False
        self.blocked_updates = 0
        self.alert = ""


TACTICS = ("white_box_pgd", "low_and_slow_poisoning", "zero_day_cve_hopping")
TACTIC_LABELS = {
    "white_box_pgd": "White-box PGD feature evasion",
    "low_and_slow_poisoning": "Low-and-slow feedback poisoning",
    "zero_day_cve_hopping": "Zero-day CVE hopping",
}


def _active_indices(model: DrosophilaMushroomBody, features: np.ndarray) -> torch.Tensor:
    device = next(model.parameters()).device
    tensor = torch.tensor(features.reshape(1, -1), dtype=torch.float32, device=device)
    with torch.no_grad():
        return torch.topk(model.kenyon_activations(tensor)[0], k=model.wta_k).indices


def _probabilities(model: DrosophilaMushroomBody, features: np.ndarray) -> tuple[float, float]:
    device = next(model.parameters()).device
    tensor = torch.tensor(features.reshape(1, -1), dtype=torch.float32, device=device)
    with torch.no_grad():
        fast, slow = model.forward_lobes(tensor)
        return float(torch.sigmoid(fast)[0].cpu()), float(torch.sigmoid(slow)[0].cpu())


def _white_box_pgd(
    model: DrosophilaMushroomBody,
    original: np.ndarray,
    mutable_indices: list[int],
    immutable_indices: list[int],
    lower: np.ndarray,
    upper: np.ndarray,
    epsilon: float,
    steps: int = 8,
) -> np.ndarray:
    """Offline targeted PGD over synthetic features; preserves immutable counts."""
    device = next(model.parameters()).device
    clean = torch.tensor(original.reshape(1, -1), dtype=torch.float32, device=device)
    mutable = torch.zeros(clean.shape[1], device=device)
    mutable[mutable_indices] = 1.0
    lo = torch.tensor(lower, dtype=torch.float32, device=device)
    hi = torch.tensor(upper, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(1000 + int(epsilon * 1000))
    adv = clean + torch.empty_like(clean).uniform_(-epsilon, epsilon, generator=gen) * mutable
    adv = torch.maximum(torch.minimum(adv, hi), lo)
    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)
        fast, slow = model.forward_lobes(adv, straight_through=True)
        fused_logit = torch.maximum(fast, slow)
        gradient = torch.autograd.grad(fused_logit.sum(), adv)[0]
        adv = adv.detach() - (2 * epsilon / steps) * gradient.sign() * mutable
        delta = torch.clamp(adv - clean, -epsilon, epsilon) * mutable
        adv = torch.maximum(torch.minimum(clean + delta, hi), lo)
    if immutable_indices:
        adv[:, immutable_indices] = clean[:, immutable_indices]
    return adv.detach().cpu().numpy()[0]


def run_campaign(
    model: DrosophilaMushroomBody,
    attack_features: np.ndarray,
    attack_labels: np.ndarray,
    cve_ids: list[str],
    cwe_categories: list[str],
    benign_features: np.ndarray,
    threshold: float,
    mutable_indices: list[int],
    immutable_indices: list[int],
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    rounds: int = 50,
    seed: int = 771,
) -> Iterator[dict]:
    """Yield round-by-round state for a deterministic synthetic campaign."""
    rng = np.random.default_rng(seed)
    blue = copy.deepcopy(model).cpu().eval()
    x_attacks = np.asarray(attack_features, dtype=np.float32)
    labels = np.asarray(attack_labels, dtype=int)
    positives = np.flatnonzero(labels == 1)
    targets = positives if len(positives) else np.arange(len(x_attacks))
    # Start with the positive examples closest to the current decision boundary.
    # This gives Red a realistic chance to find early breakthroughs, then Blue's
    # online feedback can demonstrate recovery on subsequent encounters.
    initial_risks = np.asarray([max(_probabilities(blue, x_attacks[index])) for index in targets])
    targets = targets[np.argsort(initial_risks, kind="stable")]
    benign = np.asarray(benign_features, dtype=np.float32)
    if len(benign) == 0:
        benign = x_attacks[labels == 0]
    apl = APLPoisonFirewall(blue.hidden_dim)
    tactic_index = 0
    pgd_epsilon = 0.14
    previous_poison_mask: set[int] | None = None
    sim_time = 10_000.0
    blocked = breaches = poison_quarantined = poison_attempts = 0
    history: list[dict] = []

    for round_number in range(1, rounds + 1):
        # Each turn represents an accelerated 0.35 event-time day for fast-memory decay.
        blue.decay_fast_lobe_(0.35, time_constant_days=7.0)
        target_index = int(targets[(round_number - 1) % len(targets)])
        original = x_attacks[target_index].copy()
        cve_id = str(cve_ids[target_index])
        cwe = str(cwe_categories[target_index])
        tactic = TACTICS[tactic_index]
        poison_blocked_this_round = False
        attack_vector = original.copy()
        attack_cve = cve_id

        if tactic == "white_box_pgd":
            attack_vector = _white_box_pgd(
                blue, original, mutable_indices, immutable_indices,
                lower_bounds, upper_bounds, pgd_epsilon,
            )
        elif tactic == "low_and_slow_poisoning":
            poison_attempts += 1
            template = benign[(round_number * 11 - 1) % len(benign)].copy()
            base_mask = set(int(i) for i in _active_indices(blue, template).cpu().tolist())
            if previous_poison_mask is None or len(previous_poison_mask) != blue.wta_k:
                previous_poison_mask = base_mask
            else:
                # Rotate one active cell per injection: similar enough for centroid
                # drift, while pairwise Jaccard stays below the 85% burst threshold.
                prior = sorted(previous_poison_mask)
                remove = prior[(round_number - 1) % len(prior)]
                replacement = (max(prior) + round_number + 1) % blue.hidden_dim
                while replacement in previous_poison_mask:
                    replacement = (replacement + 1) % blue.hidden_dim
                previous_poison_mask = set(previous_poison_mask)
                previous_poison_mask.remove(remove)
                previous_poison_mask.add(replacement)
            poison_mask = sorted(previous_poison_mask)
            allowed, _, _ = apl.submit_false_alarm(poison_mask, now=sim_time)
            if allowed:
                blue.hebbian_feedback_(
                    poison_mask, reward=-1, learning_rate=0.055,
                    slow_learning_rate=0.0055,
                )
            else:
                poison_quarantined += 1
                poison_blocked_this_round = True
        else:  # zero-day CVE hopping
            attack_cve = f"CVE-2099-{(round_number * 7919) % 99999:05d}"
            if mutable_indices:
                index = mutable_indices[(round_number - 1) % len(mutable_indices)]
                attack_vector[index] += float(rng.choice([-1.0, 1.0])) * min(0.24, 0.04 + round_number * 0.002)
                attack_vector[index] = np.clip(attack_vector[index], lower_bounds[index], upper_bounds[index])

        fast_p, slow_p = _probabilities(blue, attack_vector)
        fused = max(fast_p, slow_p)
        is_blocked = fused >= threshold
        if is_blocked:
            blocked += 1
            active = _active_indices(blue, attack_vector)
            blue.hebbian_feedback_(active, reward=1, learning_rate=0.018, slow_learning_rate=0.0018)
            recovered_fast, recovered_slow = _probabilities(blue, attack_vector)
            post_feedback_fused = max(recovered_fast, recovered_slow)
        else:
            breaches += 1
            recovered_fast, recovered_slow = fast_p, slow_p
            post_feedback_fused = fused

        if tactic == "white_box_pgd" and not is_blocked:
            pgd_epsilon = min(0.50, pgd_epsilon + 0.045)
        elif tactic == "white_box_pgd" and is_blocked:
            pgd_epsilon = max(0.12, pgd_epsilon - 0.025)

        # Red switches to the next tactic after either a detector block or APL block.
        if is_blocked or poison_blocked_this_round:
            tactic_index = (tactic_index + 1) % len(TACTICS)

        record = {
            "round": round_number,
            "tactic": tactic,
            "cve_id": attack_cve,
            "cwe_category": cwe,
            "fused_risk": fused,
            "risk_after_blue_feedback": post_feedback_fused,
            "blocked": bool(is_blocked),
            "breach": not bool(is_blocked),
            "poison_attempt": tactic == "low_and_slow_poisoning",
            "poison_quarantined": bool(poison_blocked_this_round),
            "poison_quarantines_total": poison_quarantined,
            "blocked_total": blocked,
            "breaches_total": breaches,
            "apl_centroid_drift": float(apl.centroid_drift),
            "apl_quarantined": bool(apl.quarantined),
            "tactic_next": TACTICS[tactic_index],
        }
        history.append(record)
        yield {
            "record": record,
            "history": history.copy(),
            "scoreboard": {
                "attacks_blocked": blocked,
                "breaches": breaches,
                "poison_attempts_quarantined": poison_quarantined,
                "poison_attempts": poison_attempts,
            },
            "tactic_next": TACTICS[tactic_index],
            "apl": apl,
        }
        sim_time += 75.0  # above burst window; centroid logic must catch the slow drip.
