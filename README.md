# Drosophila-Sec (Mushroom Body Defense Lab): Bio-Inspired Sparse Neural Defense Against Adversarial Cyberattacks

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A beginner-friendly research dashboard that models how a fruit fly’s mushroom body can help spot recurring exploit behavior, even when an attacker tries to make it look unfamiliar.

![Mushroom Body Defense Lab Demo](demo.gif)

> **Research prototype:** The attack timeline and labels are simulated from vulnerability intelligence. This project does not record attacks against a real organization, block traffic, or execute the example containment payloads.

## Why a Fruit Fly Brain?

Imagine a security guard at a busy door. Most people passing by are ordinary background activity, so the guard learns what familiar behavior looks like and pays attention when a pattern resembles a known threat. An attacker may change small details to blend in, but the overall behavior can still look familiar.

This project borrows that idea. It turns each vulnerability event into a pattern, keeps a small set of the strongest pattern signals, compares that pattern with past events, and estimates whether it may happen again. The “fruit fly brain” is a useful way to explore this design; it is a simulated machine-learning model, not a biological brain or a production security appliance.

| Term | Plain-English meaning |
|---|---|
| **CISA KEV** | CISA’s list of vulnerabilities known to have been exploited in the wild. It tells us which CVEs have real exploitation evidence. |
| **EPSS** | FIRST.org’s estimate of the chance that a vulnerability will be exploited in the near future. It is a probability estimate, not a severity score. |
| **Top-5% Winner-Take-All** | The model activates only the strongest 5% of its pattern units for an event, much like focusing on a few useful signals instead of treating every input as equally important. |
| **Hebbian Learning** | A simple learning rule: connections involved in a confirmed outcome strengthen, while connections involved in a false alarm can weaken. Here, updates are local and APL-monitored. |

### From the simple idea to the model

The biological mushroom body is associated with sparse, selective representations and learning from experience. This prototype turns those ideas into specific engineering choices:

- **20× sparse expansion:** Projection Neurons map the input features to a hidden layer twenty times wider, using a fixed binary random projection with about 10% nonzero connections.
- **Sparse firing:** Strict Top-5% Winner-Take-All (WTA) keeps the strongest hidden activities. The model uses a hard top-k mask rather than ReLU.
- **APL-inspired inhibition:** An Anterior Paired Lateral (APL) monitor checks negative-feedback patterns for rapid repetition and slower centroid drift before allowing online “false alarm” updates.
- **Dual-timescale memory:** A fast lobe decays over roughly seven event-time days; a slower lobe represents the 30-day repeat-breach target.
- **Behavioral FlyHash search:** The binary active-cell mask is compared with training events using Jaccard similarity, so similar behavior can be surfaced even when a CVE identifier differs.

Traditional CVSS severity and dense models are useful baselines, but they answer different questions. CVSS summarizes vulnerability severity; EPSS estimates exploitation likelihood; this model focuses on simulated event behavior and recurrence. It is a research comparison, not evidence that behavioral models should replace CVSS, nor a claim that the current PyTorch implementation is faster than a dense model.

## System Architecture

```mermaid
flowchart LR
    A["CISA KEV feed"] --> C["Simulated organization attack history"]
    B["FIRST EPSS API"] --> C
    C --> D["Projection Neurons"]
    D --> E["20× Kenyon Cells<br/>Top-5% WTA"]
    E --> F["Dual-Timescale MBONs<br/>Fast 7-day + Slow 30-day"]
    E --> G["APL Poison Firewall<br/>Burst + centroid drift"]
    E --> H["FlyHash Twin Search<br/>Jaccard similarity"]
    F --> I["Mushroom Body Defense Lab UI"]
    G --> I
    H --> I
```

The KEV/EPSS script downloads public vulnerability intelligence and generates a synthetic two-year event timeline. Training uses a chronological split, drops raw CVE IDs and timestamps from model inputs, and calibrates decision thresholds on a validation slice. The holdout stays in time order to reduce leakage from future events into training.

## Key Empirical Benchmarks

These values come from the checked-in `red_team_metrics.json` and `mushroom_body_metrics.json`. The calibrated metrics below use validation-selected thresholds and the 493-event chronological test set (118 positive labels, July 21–November 9, 2026). Results describe this synthetic dataset and checkpoint only.

### Calibrated clean test performance

| Model | Calibrated threshold | F1 | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Sparse Fruit Fly | 0.450 | 0.615 | 0.497 | 0.805 | 0.822 |
| Random Forest | 0.176 | 0.597 | 0.426 | 1.000 | 0.794 |

### 40-step white-box PGD evasion

The attack uses a Straight-Through Estimator (STE) to pass gradients through the hard WTA mask. Epsilon is an L∞ budget in normalized feature units; `attack_frequency` is held immutable. The Random Forest row is a transfer evaluation using the same Fruit Fly-crafted perturbations.

| Model / evaluation | Clean recall | ε = 0.05 | ε = 0.10 | ε = 0.20 | ε = 0.30 | ε = 0.50 |
|---|---:|---:|---:|---:|---:|---:|
| Sparse Fruit Fly · white-box | 0.805 | 0.754 | 0.737 | 0.686 | 0.644 | 0.627 |
| Random Forest · transferred PGD | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

The Fruit Fly model remained above 0.50 recall at every tested epsilon. This is a bounded benchmark, not a proof of adversarial robustness outside these perturbations or this dataset.

### Label-poisoning benchmark

The offline retraining experiment flips 114 of 2,270 fit labels (5%) from recurring positive to negative, then compares ROC-AUC on the same clean test set.

| Model | Clean ROC-AUC | After 5% label poisoning | Change |
|---|---:|---:|---:|
| Sparse Fruit Fly | 0.822 | 0.793 | −0.029 |
| Random Forest | 0.794 | 0.767 | −0.027 |

### APL feedback firewall checks

The automated suite exercises both firewall modes with deterministic synthetic masks.

| Scenario | Test behavior | Result |
|---|---|---|
| Rapid burst | Repeats a highly similar active-cell mask at 0, 1, 2, and 3 seconds | The fourth update is quarantined after three similar prior updates. |
| Slow centroid drift | Rotates one of ten active cells per event; adjacent Jaccard is 9/11 (0.818), with 75 seconds between updates | The mask stays below the 0.85 burst threshold; the adaptive centroid monitor quarantines the gradual drift by the ninth update. |

These are unit-level simulations of the firewall policy, not measurements of detection performance against real poisoning campaigns.

### CPU inference latency

Measured in this environment on one CPU thread with a median across repeated runs. Single-event timing used 300 iterations; batch timing used 64 events. Your hardware and software versions will change these values.

| Model | Single event (µs) | Batch of 64 total (µs) | Batch per event (µs) |
|---|---:|---:|---:|
| DrosophilaMushroomBody | 53.9 | 197.6 | 3.09 |
| Dense MLP · same hidden width | 27.9 | 37.8 | 0.59 |

The current Fruit Fly model meets the sub-millisecond single-event target, but its dense PyTorch projection path is slower than the dense MLP baseline in this measurement. The memory and FLOP profiler includes compact sparse-deployment estimates; those estimates are not the same as measured runtime for the current dense tensor implementation.

## Visuals

### Feature-budget evasion

![Feature perturbation evasion recall comparison](evasion_curve.png)

### White-box PGD evasion

![White-box PGD evasion recall comparison](whitebox_evasion_curve.png)

## Dashboard Walkthrough

The Streamlit app has the following five tabs, in order:

1. **`01 · Live attack stream`** — Replays the chronological holdout. Shows the CVE details, EPSS, fast/slow risk estimates, Random Forest comparison, CISO briefing for flagged events, example Sigma/SOAR output, Kenyon Cell heatmap, top three historical FlyHash twins, and 3D connectome. Feedback controls adapt session-local MBON weights; the APL monitor can quarantine suspicious false-alarm updates.
2. **`02 · Red-team sandbox`** — Selects a recurring positive event and lets you perturb recency, EPSS, or PGD strength. Shows whether each model catches the event and how the active-cell pattern changes. Observed attack frequency is kept fixed.
3. **`03 · Research benchmarks`** — Summarizes calibrated clean metrics, offline poisoning results, the PGD recall curve, and the two saved evasion plots.
4. **`04 · System & Edge Profiler`** — Reports memory accounting and sparse/dense compute estimates; measures single-event and batch CPU latency when you click **Run CPU latency benchmark**.
5. **`05 · Red vs. Blue Cyber War Arena`** — Launches a deterministic 50-round offline campaign. The scoreboard counts blocked attacks, breaches, and quarantined poison attempts while the chart follows Red-team pressure and Blue-team recovery.

All feedback and campaign actions are local demonstrations. The dashboard does not send attack traffic or execute the generated containment examples.

## Repository Contents

| File | Purpose |
|---|---|
| `generate_org_attack_history.py` | Downloads KEV and EPSS data and builds the simulated CSV timeline. |
| `org_attack_history.csv` | Generated event-level dataset used by this checkout. |
| `train_mushroom_body.py` | Chronological split, preprocessing, model training, and saved artifacts. |
| `red_team_eval.py` | Calibrated model comparison, evasion/poisoning experiments, and metric/plot generation. |
| `cyber_war_arena.py` | Offline adaptive attacker campaign and APL firewall implementation. |
| `edge_and_soar.py` | Example Sigma/SOAR payload generation and CPU/memory profiling helpers. |
| `app.py` | Streamlit dashboard and interactive visualizations. |
| `tests/test_pipeline.py` | Seven deterministic pipeline, security-rule, widget-key, syntax, and import checks. |
| `drosophila_mushroom_body.pt`, `random_forest_baseline.joblib` | Saved model artifacts required to launch the app. |
| `red_team_metrics.json`, `evasion_curve.png`, `whitebox_evasion_curve.png` | Saved benchmark values and figures used by the dashboard and README. |
| `demo.gif` | Short screen recording of the dashboard. |

## Quickstart

### Requirements

Python 3.10 or newer is recommended. From the repository root, create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the model and dashboard dependencies:

```bash
pip install -r requirements-model.txt
```

### Run the pipeline tests

```bash
python -m pytest -q -W error
```

Expected result for this checkout: **7 passed**. `-W error` treats warnings as errors so test runs surface deprecations and runtime warnings.

### Launch the Orange & White dashboard

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. The theme is configured in `.streamlit/config.toml`.

### Regenerate data and models (optional)

The current checkout includes the CSV, model files, metric JSON, and plots. To rebuild them, run these from the project root:

```bash
python generate_org_attack_history.py
python train_mushroom_body.py
python red_team_eval.py
```

The data-generation script contacts the public CISA KEV feed and FIRST.org EPSS API, so it needs network access. Regenerating it will create a new synthetic timeline and can change the benchmark values shown above. Re-run the tests and update this README if you replace the checked-in artifacts.

## Reproducibility and Limitations

- This timeline is simulated. KEV indicates known exploitation of a CVE; the generated organization-level attack events and re-exploitation labels are synthetic.
- The test set is chronological and uses CVE IDs/timestamps only for display and data organization, not as model input features.
- Thresholds are selected on a validation slice. Reported test metrics are for the final chronological holdout and one saved run.
- PGD and poisoning results depend on their budgets, frozen-feature assumptions, seeds, and synthetic labels.
- “FlyHash,” MBON, Kenyon Cell, and APL names describe inspirations and analogies implemented in software; they do not claim exact biological equivalence.
- Sigma YAML and SOAR JSON are illustrative outputs. Review and validate them in an appropriate environment before any operational use; this dashboard does not execute them.
- This project is for research and education. It is not a substitute for patch management, incident response, asset context, or security-engineering review.

## License

This project is licensed under the [MIT License](LICENSE). CISA KEV and FIRST EPSS data are fetched from their respective public services; follow their current terms and attribution guidance when redistributing derived data.
