# Mushroom Body Defense Lab — Design Handoff

**Artifact:** Streamlit dashboard handoff  
**Product:** Synthetic vulnerability re-exploitation research and red-team demo  
**Source implementation:** [`app.py`](app.py)  
**Audience:** Security operations, threat research, ML engineering, and dashboard maintainers

## 1. Problem and goal

The dashboard combines a chronological attack replay, a sparse Drosophila-inspired classifier, a Random Forest comparator, adversarial evaluation, and an online feedback demo. The interface should make risk and model behavior inspectable without implying that simulated events represent live incidents. The goal is a single research workbench where analysts can understand why an event is flagged, inspect model behavior, try controlled perturbations, and review measured robustness and runtime metrics.

All data shown is generated from the local simulated CSV and model artifacts. The replay and arena are offline simulations; they do not send traffic or invoke external containment actions.

## 2. Users and primary tasks

- **SOC/CISO reviewer:** understand a flagged event, its behavioral twin, dual-lobe risk, potential telemetry anomalies, and recommended response.
- **Detection engineer:** inspect Kenyon Cell activations, perturb a recurring event, compare model metrics, and run robustness experiments.
- **ML/platform engineer:** assess memory and inference latency and replay a controlled Red-vs-Blue campaign.

## 3. Screen list and navigation

The application is a single Streamlit page with five tabs, in this order:

1. **Live attack stream** — chronological holdout replay, lobe scores, CISO briefing, Sigma/SOAR examples, APL feedback, FlyHash historical twins, activation heatmap, and 3D connectome.
2. **Red-team sandbox** — select a recurring event and adjust days-since-seen, EPSS noise, and PGD strength; compare lobe and Random Forest decisions.
3. **Research benchmarks** — calibrated clean metrics, poisoning results, PGD curves, and generated evasion plots.
4. **System & Edge Profiler** — memory accounting, sparse/dense compute estimates, and on-demand CPU latency measurements.
5. **Red vs. Blue Cyber War Arena** — deterministic 50-round offline campaign with live counters, tactic state, centroid drift, and a tug-of-war plot.

### Primary flows

**Review a flagged event**  
Open Live attack stream → start the feed → read event metadata and fast/slow lobe indicators → inspect the generated CISO briefing and containment example → compare the three historical FlyHash twins → inspect active-cell and connectome views → optionally submit local dopamine feedback.

**Probe evasion behavior**  
Open Red-team sandbox → select a recurring positive event → adjust one or more controls → compare risk and catch/foiled state → inspect how the active-cell heatmap changes.

**Review resilience or run a campaign**  
Open Research benchmarks for saved results, or open the arena → set animation delay → launch the 50-round simulation → watch counters and risk/recovery curves → inspect the round log and APL quarantine alert.

## 4. Visual system

The current visual direction is a dark, instrument-panel interface with cyan/teal as the active-neuron and primary-action color. Use the following tokens as the shared reference when changing styles.

| Token | Value | Use |
|---|---|---|
| `color.canvas` | `#080d16` | Main background base |
| `color.canvas-glow` | `#142238` | Upper-left radial background highlight |
| `color.surface` | `#0e1726` | Event panels and contained content |
| `color.surface-raised` | `#121e30` | Metric cards |
| `color.border` | `#25334a` | Cards, separators, control outlines |
| `color.text` | `#e7edf7` | Main text |
| `color.text-muted` | `#91a4bd` | Supporting text and metadata |
| `color.accent` | `#67e8c2` | Selected tab, primary focus, highlight |
| `color.neuron-active` | `#00e5ff` | Active Kenyon Cells / connectome path |
| `color.success` | `#73ff9a` | Recovery / positive outcome |
| `color.warning` | `#fbbf24` | APL and caution state |
| `color.critical` | `#dc294f` | High-risk lobe / breach alert |
| `radius.control` | `10px` | Buttons and compact controls |
| `radius.card` | `14px` | Metric cards and panels |
| `space.card` | `16px 18px` | Metric card inner spacing |
| `font.body` | `Inter, Segoe UI, sans-serif` | Plotly chart and interface fallback |
| `font.heading` | Streamlit heading with slightly tight tracking | Page and section titles |

### Layout and spacing

- Center page content at a maximum width of approximately 1500px, with generous top padding.
- Keep the page title and short explanatory subtitle above the five-tab navigation.
- Use metric cards for model scores and campaign totals; use bordered containers for briefing and historical-twin content.
- In Live Attack Stream, reserve more width for the visualization column than the event-summary column. Keep event identity, date, EPSS, CWE, risk, and mitigation easy to scan before charts.
- Use Plotly transparent backgrounds so charts sit on the same dark canvas as the rest of the page.
- Keep large supporting content in expanders (payload YAML/JSON, memory accounting, campaign log); keep the CISO briefing directly visible for flagged events.

## 5. Component and state specifications

### Shared page shell

- **Hero kicker:** uppercase context label, accent color, increased tracking.
- **Page title/subtitle:** product name plus explicit synthetic-data context.
- **Five tabs:** numbered, concise labels; active tab has accent underline and brighter text.
- **Metric card:** label, primary numeric value, optional delta/qualifier; do not rely on color alone to communicate a result.

### Live attack stream

- Replay speed slider: 0.2–4 events/second.
- Dopamine learning-rate slider: bounded feedback rate.
- `Simulate Live Feed` starts/restarts from the beginning after completion; `Pause` holds the current position.
- Event summary shows CVE ID, chronological event position/date, CWE, EPSS, observed count, days since last seen, and ground-truth label.
- Fast 7-day and slow 30-day lobe metrics each compare with the calibrated threshold; Random Forest uses its own calibrated threshold.
- A flagged event (fused max of fast/slow above the Fruit Fly threshold) shows a **CISO Security Briefing** explaining behavioral twin evidence, active KC input drive, telemetry mismatch rules, and prioritized mitigations, plus expandable Sigma and SOAR example payloads.
- **APL firewall state:** monitoring or quarantined; show burst/centroid evidence and blocked-update count. Quarantine alerts use text plus amber/red state styling.
- **Feedback actions:** confirm repeat, mark false alarm, simulate poisoning, reset synapses. Once feedback has been applied to the current event, disable the two single-label actions for that event. Simulated poisoning and reset remain separately available. Show before/after lobe risk and whether the update was applied or blocked.
- **Historical twin card:** top three distinct CVEs with CWE, Jaccard similarity, and repeat-breach outcome.
- **Activation heatmap:** binary WTA mask, with hover values for KC activation and fired state.
- **3D connectome:** projection/input layer, sampled Kenyon Cell cloud, two MBON lobes, and APL hub. Active KCs are cyan; high-risk MBONs are crimson; quarantine hub is amber.

### Red-team sandbox

- Select among recurring positive events; if none exist, show an explanatory empty state.
- Controls alter `days_since_last_seen`, EPSS perturbation, and PGD epsilon; observed `attack_frequency` remains immutable.
- Show Fruit Fly fast/slow lobe and Random Forest probabilities with textual `CAUGHT`/`FOOLED` labels.
- Heatmap updates with the perturbed event. Clearly label this as an offline synthetic perturbation.

### Research benchmarks

- Display calibrated clean F1, precision, recall, and ROC-AUC where available.
- Poisoning comparison includes clean and poisoned ROC-AUC plus delta.
- PGD plot labels the Fruit Fly white-box curve and Random Forest transfer curve.
- Show generated PNG charts when present; otherwise show a direct instruction or neutral missing-artifact message.
- Missing/corrupt metrics JSON should not break the tab; preserve the informational fallback.

### System & Edge Profiler

- KPI row includes compact active footprint, resident PyTorch tensor memory, projection density/nonzero count, and WTA active-cell count.
- Expandable memory table explains compact-layout assumptions.
- FLOP table compares sparse-design estimates with same-width dense MLP estimates.
- `Run CPU latency benchmark` triggers the measurement and caches results in session state; show single-event and batch/per-event latency.
- Success/warning messages state the measured result and 1ms criterion; do not present FLOP estimates as measured latency.

### Red-vs-Blue arena

- Animation delay slider: 0–0.20 seconds per round.
- `Launch 50-Round AI Cyber War` starts a fresh deterministic campaign on a private detector copy.
- Keep three counters visible throughout: attacks blocked, breaches, and poison attempts quarantined.
- Each round reports tactic, CVE, risk, outcome, next tactic, and APL centroid drift.
- Tug-of-war chart plots pre-feedback red pressure, post-feedback blue recovery, cumulative blocks/breaches, quarantine count, and calibrated threshold.
- After completion, retain the chart, counters, APL alert, and expandable round log across Streamlit reruns.

## 6. Interaction and motion

- The live feed advances on a timed Streamlit fragment; retain a minimum inspection hold for each event and pause without changing the current event.
- Sliders update predictions and visualizations on rerun; keep each control adjacent to the output it affects.
- Arena chart and scoreboard update once per simulated round. Delay is user-controlled and should default to a restrained pace; zero delay remains available.
- Use subtle color/line changes for state transitions. Avoid flashing, rapid pulsing, or animation that obscures plotted values. Respect reduced-motion preferences if custom animation is introduced.
- Plotly hover is supplementary. The core conclusion (risk, fired state, block/breach) must also appear as text, metrics, or table fields.

## 7. Responsive behavior

The current page is a wide desktop dashboard with a 1500px content cap. Preserve full-width charts and allow multi-column metric rows to wrap or stack on narrow windows. Below roughly 900px, use a single-column order for event summary then visual analysis; tables may scroll horizontally. Below roughly 600px, stack controls and metrics, shorten tab copy only if labels remain understandable, and keep primary actions full width. The 3D connectome should retain usable height and touch orbit/zoom; include event details and neuron-state explanation outside the canvas so the chart is not the only source of meaning.

## 8. Content and accessibility

- Preserve visible labels for all sliders and buttons; use descriptive labels rather than icon-only controls.
- Maintain visible keyboard focus on tabs, sliders, buttons, expanders, and data tables. Confirm keyboard access to the Streamlit tab sequence and chart controls.
- Check contrast for muted copy and small chart labels against dark surfaces. Do not use crimson/green as the only distinction; pair colors with labels such as `FLAG`, `CAUGHT`, `FOOLED`, `BLOCKED`, or `BREACH`.
- Provide meaningful chart titles, axis titles, and hover labels. Avoid relying on color alone for active vs. dormant neuron state; include fired status in heatmap hover and connectome hover.
- Keep CVE IDs, event counts, thresholds, and risk values formatted consistently. State when EPSS/CWE values are unavailable rather than silently substituting plausible values.
- Keep a plain-language caption that the data is synthetic and containment output is an example, not an executed response.

## 9. Assets

No raster imagery is required. The dashboard is data-led and uses Plotly charts. Use original inline/vector iconography only if a future revision needs icons; keep icons decorative when adjacent text already names the action. Required generated chart files are `evasion_curve.png` and `whitebox_evasion_curve.png`; missing files should retain explanatory placeholders. Avoid embedding external logos or trademarks.

## 10. Edge cases and error states

- Missing model, data, or forest artifact: show a clear setup error and generation command; do not render misleading empty metrics.
- Empty chronological test data or zero positive labels: explain that replay/recurring-event actions are unavailable and avoid division-by-zero in progress and scores.
- Missing EPSS or CWE: show `Unavailable` or `Unknown` consistently.
- Missing historical twins: explain that no training match was found; keep live risk assessment visible.
- Missing benchmark JSON or image: show the existing run/generation instruction.
- Quarantined APL: clearly state that further negative feedback is blocked; Reset Synapses is the recovery path.
- Campaign has no eligible positive attack examples or benign templates: show a clear campaign error or fallback status before launch.
- Very wide tables: allow horizontal scroll and keep headers visible where Streamlit supports it.

## 11. Design QA checklist

- [ ] All five tabs load without hidden prerequisites beyond the displayed artifact setup message.
- [ ] Live stream starts, pauses, completes, and restarts; event dates remain chronological.
- [ ] Flagged events show the CISO briefing and containment examples; non-flagged events do not imply an incident.
- [ ] Briefing twin percentage and repeat-breach outcome agree with the twin table; fast/slow scores and threshold agree with metric cards.
- [ ] Active KCs in the heatmap/connectome match the selected event; APL amber/quarantine status matches firewall state.
- [ ] Feedback updates only session adaptation state, updates risk immediately, blocks quarantined negative updates, and resets cleanly.
- [ ] Sandbox preserves observed attack count while updating predictions and active-cell visuals.
- [ ] Missing benchmark artifacts produce a useful empty state rather than a stack trace.
- [ ] Profiler distinguishes estimates from measured CPU timing and retains results on rerun.
- [ ] Arena completes 50 rounds, updates all three counters live, records all tactics, and retains the final log after rerun.
- [ ] Keyboard focus is visible, control labels are clear, and text alternatives communicate chart state without color alone.
- [ ] Check desktop, tablet, and narrow mobile widths for clipped controls, unreadable tables, and unusable charts.
- [ ] Synthetic-data and non-operational-containment disclosures remain visible and unambiguous.

## 12. Implementation follow-ups

1. Validate narrow-width layout in an actual browser; Streamlit columns and tabs can compress unpredictably on mobile.
2. Add explicit guards for empty test/positive sets in replay and arena paths.
3. Consider a downloadable text/Markdown briefing for incident-review workflows; keep generated content deterministic and evidence-linked.
4. Verify Plotly keyboard behavior and provide a compact data-table alternative for chart-only comparisons where needed.
