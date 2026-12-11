"""Deterministic integration checks for the Mushroom Body research pipeline."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from app import nearest_historical_twins
from cyber_war_arena import APLPoisonFirewall, TACTICS, run_campaign
from train_mushroom_body import DrosophilaMushroomBody


ROOT = Path(__file__).resolve().parents[1]


def _model(seed: int = 17) -> DrosophilaMushroomBody:
    return DrosophilaMushroomBody(input_dim=4, seed=seed).eval()


def test_wta_mask_has_exactly_five_percent_active_cells() -> None:
    model = _model()
    inputs = torch.randn(12, 4, generator=torch.Generator().manual_seed(100))

    mask = model.kenyon_mask(inputs)

    assert model.hidden_dim == 80
    assert model.wta_k == model.hidden_dim // 20
    assert torch.all(mask.sum(dim=1) == model.wta_k)
    assert torch.all((mask == 0) | (mask == 1))


def test_apl_firewall_quarantines_rapid_similar_poison_burst() -> None:
    firewall = APLPoisonFirewall(hidden_dim=200)
    same_mask = list(range(10))

    decisions = [
        firewall.submit_false_alarm(same_mask, now=float(second))[0]
        for second in (0, 1, 2, 3)
    ]

    assert decisions == [True, True, True, False]
    assert firewall.quarantined
    assert "Burst quarantine" in firewall.alert
    assert firewall.blocked_updates == 1


def test_apl_firewall_catches_spaced_centroid_drift_below_burst_similarity() -> None:
    firewall = APLPoisonFirewall(hidden_dim=100)
    mask = list(range(10))
    previous = None
    allowed_results = []

    # Change one of ten active cells each time. Consecutive Jaccard is 9/11,
    # below the 85% burst threshold; updates are 75 seconds apart, outside the
    # rapid-burst window, but still inside the 60-minute centroid window.
    for index in range(12):
        if index:
            mask = mask[1:] + [10 + index - 1]
        current = frozenset(mask)
        if previous is not None:
            jaccard = len(current & previous) / len(current | previous)
            assert jaccard < 0.85
        allowed, _, _ = firewall.submit_false_alarm(mask, now=float(index * 75))
        allowed_results.append(allowed)
        previous = current
        if not allowed:
            break

    assert allowed_results[:8] == [True] * 8
    assert allowed_results[-1] is False
    assert firewall.quarantined
    assert "Centroid drift quarantine" in firewall.alert
    assert firewall.centroid_drift >= firewall.centroid_drift_threshold


def test_flyhash_twin_jaccard_scores_are_bounded() -> None:
    model = _model()
    generator = torch.Generator().manual_seed(77)
    train_features = torch.randn(6, 4, generator=generator)
    train_hashes = model.kenyon_mask(train_features).bool().numpy()
    training = pd.DataFrame(
        {
            "cve_id": [f"CVE-2026-{index:05d}" for index in range(6)],
            "cwe_category": ["CWE-79", "CWE-89", "Unknown", "CWE-22", "CWE-20", "CWE-79"],
            "re_exploited_30d": [1, 0, 1, 0, 0, 1],
        }
    )
    query = torch.randn(4, generator=torch.Generator().manual_seed(23)).numpy()

    twins = nearest_historical_twins(
        {"fly": model, "train_hashes": train_hashes, "fit": training}, query, top_n=3
    )

    scores = twins["Similarity"].str.rstrip("%").astype(float) / 100.0
    assert len(twins) == 3
    assert scores.between(0.0, 1.0, inclusive="both").all()


def test_cyber_war_arena_completes_fifty_rounds() -> None:
    model = _model(seed=31)
    rng = np.random.default_rng(31)
    attack_features = rng.normal(size=(9, 4)).astype(np.float32)
    benign_features = rng.normal(size=(7, 4)).astype(np.float32)
    labels = np.ones(len(attack_features), dtype=np.int64)

    states = list(
        run_campaign(
            model=model,
            attack_features=attack_features,
            attack_labels=labels,
            cve_ids=[f"CVE-2026-{index:05d}" for index in range(len(labels))],
            cwe_categories=["CWE-79"] * len(labels),
            benign_features=benign_features,
            threshold=1.0,
            mutable_indices=[0, 1, 2],
            immutable_indices=[3],
            lower_bounds=np.full(4, -4.0, dtype=np.float32),
            upper_bounds=np.full(4, 4.0, dtype=np.float32),
            rounds=50,
            seed=11,
        )
    )

    assert len(states) == 50
    assert [state["record"]["round"] for state in states] == list(range(1, 51))
    assert all(state["record"]["tactic"] in TACTICS for state in states)
    assert states[-1]["scoreboard"]["attacks_blocked"] + states[-1]["scoreboard"]["breaches"] == 50


def test_python_sources_compile_and_explicit_streamlit_widget_keys_are_unique() -> None:
    source_files = sorted(ROOT.glob("*.py"))
    assert source_files
    for source in source_files:
        compile(source.read_text(encoding="utf-8"), str(source), "exec")

    app_tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    widget_keys: dict[str, list[int]] = {}
    for node in ast.walk(app_tree):
        if not isinstance(node, ast.Call):
            continue
        for keyword in node.keywords:
            if keyword.arg == "key" and isinstance(keyword.value, ast.Constant):
                widget_keys.setdefault(str(keyword.value.value), []).append(node.lineno)

    duplicates = {key: lines for key, lines in widget_keys.items() if len(lines) > 1}
    assert not duplicates, f"Duplicate explicit Streamlit widget keys: {duplicates}"


def test_project_python_files_have_no_unused_imports() -> None:
    for source in ROOT.rglob("*.py"):
        if "__pycache__" in source.parts:
            continue
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        imported: list[tuple[str, int]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend((alias.asname or alias.name.split(".")[0], node.lineno) for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.extend(
                    (alias.asname or alias.name, node.lineno)
                    for alias in node.names
                    if alias.name != "*" and alias.name != "annotations"
                )
        used = {
            node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        unused = [(name, line) for name, line in imported if name not in used]
        assert not unused, f"Unused imports in {source.relative_to(ROOT)}: {unused}"

