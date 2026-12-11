"""Defensive SOAR payload generation and CPU edge profiling helpers."""

from __future__ import annotations

import json
import math
import statistics
import time
import uuid
from typing import Any

import torch
from torch import nn

from train_mushroom_body import DrosophilaMushroomBody


def _yaml_string(value: object) -> str:
    """JSON strings are valid YAML double-quoted scalars."""
    return json.dumps(str(value), ensure_ascii=False)


def _cwe_id(value: object) -> str | None:
    import re

    match = re.search(r"\bCWE-\d+\b", str(value), flags=re.IGNORECASE)
    return match.group(0).upper() if match else None


def generate_sigma_rule(event: dict[str, Any], twin: dict[str, Any] | None = None) -> str:
    """Create a Sigma rule over normalized application security telemetry."""
    cve_id = str(event.get("cve_id", "UNKNOWN-CVE"))
    cwe_category = str(event.get("cwe_category", "Unknown"))
    twin = twin or {}
    twin_cve = str(twin.get("CVE ID", ""))
    twin_similarity = str(twin.get("Similarity", ""))
    rule_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"mushroom-body:{cve_id}:{twin_cve}:{event.get('event_date', '')}"))
    cwe_code = _cwe_id(cwe_category)
    descriptions = [f"Detects exploit telemetry for {cve_id} ({cwe_category})"]
    if twin_cve:
        descriptions.append(f"and its {twin_similarity} FlyHash behavioral twin {twin_cve}")
    description = " ".join(descriptions) + "."

    selectors = [
        "  selection_cve:",
        f"    cve_id: {_yaml_string(cve_id)}",
    ]
    conditions = ["selection_cve"]
    if cwe_code:
        selectors.extend([
            "  selection_cwe:",
            f"    cwe_id: {_yaml_string(cwe_code)}",
        ])
        conditions.append("selection_cwe")
    if twin_cve:
        selectors.extend([
            "  selection_behavioral_twin:",
            f"    related_cve_id: {_yaml_string(twin_cve)}",
        ])
        conditions.append("selection_behavioral_twin")
    references = [f"  - https://nvd.nist.gov/vuln/detail/{cve_id}"]
    if twin_cve:
        references.append(f"  - https://nvd.nist.gov/vuln/detail/{twin_cve}")

    return "\n".join([
        f"title: {_yaml_string('Zero-Trust exploit behavior - ' + cve_id)}",
        f"id: {_yaml_string(rule_id)}",
        "status: experimental",
        f"description: {_yaml_string(description)}",
        "author: Mushroom Body Defense Lab",
        "references:", *references,
        "logsource:",
        "  category: application",
        "  definition: Normalized application telemetry must expose cve_id, cwe_id, and related_cve_id fields.",
        "detection:", *selectors,
        f"  condition: {' or '.join(conditions)}",
        "fields:",
        "  - cve_id",
        "  - cwe_id",
        "  - related_cve_id",
        "  - source.ip",
        "  - host.name",
        "falsepositives:",
        "  - Authorized vulnerability scanning or exploit validation",
        "level: high",
        "tags:",
        "  - attack.initial_access",
        "",
    ])


def generate_soar_payload(
    event: dict[str, Any],
    twin: dict[str, Any] | None,
    fast_probability: float,
    slow_probability: float,
    threshold: float,
) -> str:
    """Return a copy-pasteable JSON virtual-patch/quarantine webhook body."""
    twin = twin or {}
    agreement = fast_probability >= threshold and slow_probability >= threshold
    payload = {
        "schema_version": "1.0",
        "event_id": f"mushroom-body:{event.get('cve_id', 'unknown')}:{event.get('event_date', 'unknown')}",
        "action": "zero_trust.virtual_patch_and_quarantine",
        "priority": "P1_CRITICAL" if agreement else "P2_HIGH",
        "risk": {
            "fast_lobe_7d": round(float(fast_probability), 6),
            "slow_lobe_30d": round(float(slow_probability), 6),
            "fused_probability": round(max(float(fast_probability), float(slow_probability)), 6),
            "calibrated_threshold": round(float(threshold), 6),
            "dual_lobe_agreement": agreement,
        },
        "target": {
            "cve_id": str(event.get("cve_id", "UNKNOWN-CVE")),
            "cwe_category": str(event.get("cwe_category", "Unknown")),
            "nearest_behavioral_twin": {
                "cve_id": twin.get("CVE ID"),
                "similarity": twin.get("Similarity"),
                "repeat_breach": twin.get("Repeat breach"),
            },
        },
        "containment": [
            {
                "type": "virtual_patch",
                "mode": "deny_matching_exploit_telemetry",
                "match": {
                    "cve_id": str(event.get("cve_id", "UNKNOWN-CVE")),
                    "cwe_category": str(event.get("cwe_category", "Unknown")),
                    "related_behavioral_twin_cve": twin.get("CVE ID"),
                },
                "scope": "affected_asset_group",
            },
            {
                "type": "zero_trust_quarantine",
                "action": "isolate_affected_workload",
                "duration_minutes": 60,
                "require_human_release": True,
            },
        ],
        "idempotency_key": str(uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"contain:{event.get('cve_id', '')}:{event.get('event_date', '')}:{twin.get('CVE ID', '')}",
        )),
    }
    return json.dumps(payload, indent=2)


class DenseMLP(nn.Module):
    """Dense same-width two-output comparison model for latency profiling."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.output_layer = nn.Linear(hidden_dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_layer(self.activation(self.input_layer(x)))


def model_footprint(model: DrosophilaMushroomBody) -> dict[str, int | float]:
    """Exact byte accounting for resident tensors and a compact sparse edge layout.

    Compact projection uses CSC column offsets plus uint16 input indices. Since
    the fixed projection values are binary ones, no edge values need storage.
    Per-event scratch includes input, dense pre-WTA activities, WTA indices,
    selected activities, and two output logits.
    """
    projection = model.projection.detach().cpu()
    input_dim, hidden_dim = projection.shape
    nonzero = int(torch.count_nonzero(projection).item())
    active_k = int(model.wta_k)
    assert bool(torch.all((projection == 0) | (projection == 1)))
    input_index_bytes = 2 if input_dim <= 65535 else 4
    kc_index_bytes = 2 if hidden_dim <= 65535 else 4

    projection_bytes = nonzero * input_index_bytes + (hidden_dim + 1) * 4
    lobe_parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for lobe in (model.slow_mbon, model.fast_mbon)
        for parameter in lobe.parameters()
    )
    wta_index_bytes = active_k * kc_index_bytes
    scratch_bytes = (
        input_dim * 4 + hidden_dim * 4 + wta_index_bytes
        + active_k * 4 + 2 * 4
    )
    compact_total = projection_bytes + lobe_parameter_bytes + scratch_bytes
    resident_pytorch_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in list(model.parameters()) + list(model.buffers())
    )
    return {
        "input_dim": int(input_dim),
        "hidden_dim": int(hidden_dim),
        "wta_k": active_k,
        "projection_nonzeros": nonzero,
        "projection_density": float(nonzero / projection.numel()),
        "compressed_projection_bytes": int(projection_bytes),
        "two_lobe_parameter_bytes": int(lobe_parameter_bytes),
        "wta_index_bytes": int(wta_index_bytes),
        "single_event_scratch_bytes": int(scratch_bytes),
        "compact_active_total_bytes": int(compact_total),
        "compact_active_total_kb": float(compact_total / 1024),
        "resident_pytorch_tensor_bytes": int(resident_pytorch_bytes),
        "resident_pytorch_tensor_kb": float(resident_pytorch_bytes / 1024),
        "sparse_projection_flops_estimate": int(
            sum(max(int(degree) - 1, 0) for degree in torch.count_nonzero(projection, dim=0).tolist())
            + 4 * active_k + 1
        ),
        "dense_runtime_flops_estimate": int(
            2 * input_dim * hidden_dim + hidden_dim + 4 * hidden_dim + 1
        ),
        "wta_comparison_estimate": int(hidden_dim * max(1, math.ceil(math.log2(max(2, active_k))))),
        "dense_mlp_flops_estimate": int(2 * input_dim * hidden_dim + hidden_dim + 4 * hidden_dim),
        "dense_mlp_parameter_bytes": int(
            (input_dim * hidden_dim + hidden_dim + hidden_dim * 2 + 2) * 4
        ),
        "dense_mlp_active_bytes": int(
            (input_dim * hidden_dim + hidden_dim + hidden_dim * 2 + 2) * 4
            + input_dim * 4 + hidden_dim * 4 + 2 * 4
        ),
    }


def _median_latency_us(callable_fn, iterations: int, repeats: int = 5) -> float:
    for _ in range(40):
        callable_fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        for _ in range(iterations):
            callable_fn()
        elapsed = time.perf_counter_ns() - start
        samples.append(elapsed / iterations / 1000.0)
    return float(statistics.median(samples))


def benchmark_cpu(
    model: DrosophilaMushroomBody,
    input_dim: int,
    batch_size: int = 64,
    iterations: int = 300,
) -> dict[str, float | int | str]:
    """Measure actual inference medians on one CPU thread, with no gradients."""
    cpu_model = DrosophilaMushroomBody(input_dim, seed=42)
    cpu_model.load_state_dict(model.state_dict())
    cpu_model.eval()
    dense = DenseMLP(input_dim, input_dim * 20).eval()
    generator = torch.Generator().manual_seed(42)
    single = torch.randn((1, input_dim), generator=generator)
    batch = torch.randn((batch_size, input_dim), generator=generator)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            dmb_single = _median_latency_us(lambda: cpu_model.forward_lobes(single), iterations)
            mlp_single = _median_latency_us(lambda: dense(single), iterations)
            dmb_batch = _median_latency_us(lambda: cpu_model.forward_lobes(batch), max(30, iterations // 5))
            mlp_batch = _median_latency_us(lambda: dense(batch), max(30, iterations // 5))
    finally:
        torch.set_num_threads(previous_threads)
    return {
        "device": "CPU / single thread",
        "batch_size": batch_size,
        "iterations_single": iterations,
        "DrosophilaMushroomBody_single_us": dmb_single,
        "DenseMLP_single_us": mlp_single,
        "DrosophilaMushroomBody_batch_total_us": dmb_batch,
        "DenseMLP_batch_total_us": mlp_batch,
        "DrosophilaMushroomBody_batch_per_event_us": dmb_batch / batch_size,
        "DenseMLP_batch_per_event_us": mlp_batch / batch_size,
    }
