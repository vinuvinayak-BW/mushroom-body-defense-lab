"""Evaluate evasion and label-poisoning robustness on the chronological holdout.

Run after train_mushroom_body.py has produced its model artifacts:
    python red_team_eval.py

The evaluation is against a synthetic attack-history dataset. Evasion changes
only positive holdout events; poisoning flips 5% of training labels among
recurring positive events. No identifier or timestamp is model input.
"""

from __future__ import annotations

import math
import random
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from train_mushroom_body import (
    DATA_PATH,
    EPOCHS,
    LEARNING_RATE,
    SEED,
    DrosophilaMushroomBody,
    calibration_split,
    chronological_split,
    prepare_features,
)


HERE = Path(__file__).parent
TORCH_MODEL_PATH = HERE / "drosophila_mushroom_body.pt"
FOREST_PATH = HERE / "random_forest_baseline.joblib"
POISON_FRACTION = 0.05
PGD_EPSILONS = (0.05, 0.10, 0.20, 0.30, 0.50)
WHITEBOX_PLOT_PATH = HERE / "whitebox_evasion_curve.png"
RESULTS_PATH = HERE / "red_team_metrics.json"
PGD_STEPS = 40


def build_forest(feature_names: list[str]) -> Pipeline:
    numeric = [c for c in feature_names if c != "cwe_category"]
    categorical = [c for c in feature_names if c == "cwe_category"]
    transformers = []
    if numeric:
        transformers.append(("numeric", SimpleImputer(strategy="median"), numeric))
    if categorical:
        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=True)
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", encoder),
        ]), categorical))
    return Pipeline([
        ("features", ColumnTransformer(transformers)),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            random_state=SEED,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=-1,
        )),
    ])


def predict_mushroom_body(model: DrosophilaMushroomBody, features: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    tensor = torch.tensor(features, dtype=torch.float32, device=device)
    with torch.no_grad():
        return torch.sigmoid(model(tensor)).cpu().numpy()


def auc(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    return float(roc_auc_score(y_true, probabilities))


def calibrate_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    """Choose the threshold with maximum validation F1 (ties favor higher cutoff)."""
    candidates = np.unique(np.concatenate(([0.0], probabilities, [1.0])))
    scores = [f1_score(y_true, probabilities >= threshold, zero_division=0)
              for threshold in candidates]
    best = max(scores)
    index = max(i for i, score in enumerate(scores) if score == best)
    return float(candidates[index]), float(best)


def fit_mushroom_body(
    x_train: np.ndarray, y_train: np.ndarray, input_dim: int
) -> DrosophilaMushroomBody:
    """Train only on the fit slice; the later validation slice stays unseen."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DrosophilaMushroomBody(input_dim, seed=SEED).to(device)
    features = torch.tensor(x_train, dtype=torch.float32, device=device)
    labels = torch.tensor(y_train, dtype=torch.float32, device=device)
    positives = float(labels.sum())
    negatives = float(len(labels) - positives)
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([negatives / max(positives, 1.0)], device=device)
    )
    optimizer = torch.optim.Adam(model.mbon.parameters(), lr=LEARNING_RATE)
    model.train()
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        loss = loss_fn(model(features), labels)
        loss.backward()
        optimizer.step()
    return model.eval()


def pgd_evasion(
    model: DrosophilaMushroomBody,
    original: np.ndarray,
    mutable_indices: list[int],
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """Targeted L-infinity PGD minimizing positive logits using WTA STE."""
    device = next(model.parameters()).device
    clean = torch.tensor(original, dtype=torch.float32, device=device)
    if not mutable_indices:
        return original.copy()
    mutable = torch.zeros(clean.shape[1], device=device)
    mutable[mutable_indices] = 1.0
    bounds_low = torch.tensor(lower_bounds, dtype=torch.float32, device=device)
    bounds_high = torch.tensor(upper_bounds, dtype=torch.float32, device=device)
    generator = torch.Generator(device=device).manual_seed(SEED + int(epsilon * 1000))
    random_start = torch.empty_like(clean).uniform_(-epsilon, epsilon, generator=generator)
    adversarial = clean + random_start * mutable
    adversarial = torch.maximum(torch.minimum(adversarial, bounds_high), bounds_low)
    adversarial[:, mutable == 0] = clean[:, mutable == 0]
    alpha = (2.0 * epsilon) / PGD_STEPS

    model.eval()
    for _ in range(PGD_STEPS):
        adversarial = adversarial.detach().requires_grad_(True)
        logits = model(adversarial, straight_through=True)
        # For positive events, minimizing the logit drives the prediction toward 0.
        gradient = torch.autograd.grad(logits.sum(), adversarial)[0]
        candidate = adversarial.detach() - alpha * gradient.sign() * mutable
        delta = torch.clamp(candidate - clean, min=-epsilon, max=epsilon) * mutable
        adversarial = clean + delta
        adversarial = torch.maximum(torch.minimum(adversarial, bounds_high), bounds_low)
        adversarial[:, mutable == 0] = clean[:, mutable == 0]
    return adversarial.detach().cpu().numpy()


def inverse_numeric_features(
    fit: pd.DataFrame,
    adversarial_features: np.ndarray,
    attacked_frame: pd.DataFrame,
    positions: np.ndarray,
    numeric_columns: list[str],
    mutable_columns: list[str],
) -> None:
    """Copy normalized PGD values back to the raw dataframe for RF transfer scoring."""
    for column in mutable_columns:
        if column not in numeric_columns:
            continue
        attacked_frame[column] = pd.to_numeric(attacked_frame[column], errors="coerce").astype(float)
        index = numeric_columns.index(column)
        values = pd.to_numeric(fit[column], errors="coerce")
        median = values.median()
        values = values.fillna(0.0 if pd.isna(median) else median)
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        if not np.isfinite(std) or std == 0:
            std = 1.0
        raw = adversarial_features[:, index] * std + mean
        if column in {"epss", "epss_percentile"}:
            raw = np.clip(raw, 0.0, 1.0)
        attacked_frame.iloc[positions, attacked_frame.columns.get_loc(column)] = raw


def main() -> None:
    if not TORCH_MODEL_PATH.exists() or not FOREST_PATH.exists():
        raise FileNotFoundError(
            "Trained model artifacts are missing. Run python train_mushroom_body.py first."
        )
    checkpoint = torch.load(TORCH_MODEL_PATH, map_location="cpu", weights_only=True)
    clean_mb = DrosophilaMushroomBody(
        int(checkpoint["input_dim"]), seed=int(checkpoint["seed"])
    )
    clean_mb.load_state_dict(checkpoint["state_dict"])
    clean_mb.eval()
    clean_rf = joblib.load(FOREST_PATH)
    data = pd.read_csv(DATA_PATH)
    data["re_exploited_30d"] = pd.to_numeric(data["re_exploited_30d"], errors="raise").astype(int)
    training_pool, test = chronological_split(data)
    fit, validation = calibration_split(training_pool)
    x_fit, x_test, feature_names = prepare_features(fit, test)
    _, x_validation, validation_feature_names = prepare_features(fit, validation)
    if (feature_names != validation_feature_names
            or feature_names != list(checkpoint["feature_names"])
            or x_fit.shape[1] != int(checkpoint["input_dim"])):
        raise ValueError("Current data feature schema differs from the saved trained models.")

    y_fit = fit["re_exploited_30d"].to_numpy(dtype=np.int64)
    y_validation = validation["re_exploited_30d"].to_numpy(dtype=np.int64)
    y_test = test["re_exploited_30d"].to_numpy(dtype=np.int64)
    positives = y_test == 1
    if not positives.any():
        raise ValueError("The chronological test set contains no positive events for evasion evaluation.")

    validation_mb_prob = predict_mushroom_body(clean_mb, x_validation)
    validation_rf_prob = clean_rf.predict_proba(validation[feature_names])[:, 1]
    mb_threshold, mb_validation_f1 = calibrate_threshold(y_validation, validation_mb_prob)
    rf_threshold, rf_validation_f1 = calibrate_threshold(y_validation, validation_rf_prob)
    clean_mb_prob = predict_mushroom_body(clean_mb, x_test)
    clean_rf_prob = clean_rf.predict_proba(test[feature_names])[:, 1]
    def metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
        prediction = probabilities >= threshold
        return {
            "F1": float(f1_score(y_true, prediction, zero_division=0)),
            "Precision": float(precision_score(y_true, prediction, zero_division=0)),
            "Recall": float(recall_score(y_true, prediction, zero_division=0)),
        }

    mb_clean_metrics = metrics(y_test, clean_mb_prob, mb_threshold)
    rf_clean_metrics = metrics(y_test, clean_rf_prob, rf_threshold)
    calibration_table = pd.DataFrame([
        {"Model": "Sparse Fruit Fly", "Threshold": mb_threshold,
         "Validation F1": mb_validation_f1, **mb_clean_metrics},
        {"Model": "Random Forest", "Threshold": rf_threshold,
         "Validation F1": rf_validation_f1, **rf_clean_metrics},
    ])

    # Attack only continuous telemetry. attack_frequency and categorical/binary
    # input dimensions are immutable. RF results use the same PGD examples as a
    # transfer attack; the white-box gradient is computed against the Fruit Fly.
    excluded = {"cve_id", "event_date", "re_exploited_30d"}
    numeric_columns = [c for c in fit.columns if c not in excluded
                       and pd.api.types.is_numeric_dtype(fit[c])]
    mutable_columns = [c for c in ("days_since_last_seen", "epss", "epss_percentile")
                       if c in numeric_columns]
    mutable_indices = [numeric_columns.index(c) for c in mutable_columns]
    evasion_results: dict[str, dict] = {
        "Sparse Fruit Fly": {"clean": mb_clean_metrics["Recall"]},
        "Random Forest (PGD transfer)": {"clean": rf_clean_metrics["Recall"]},
    }
    positive_positions = np.flatnonzero(positives)
    lower_bounds, upper_bounds = x_fit.min(axis=0), x_fit.max(axis=0)
    for epsilon in PGD_EPSILONS:
        adv_positive = pgd_evasion(
            clean_mb, x_test[positives], mutable_indices,
            lower_bounds, upper_bounds, epsilon,
        )
        adv_all = x_test.copy()
        adv_all[positives] = adv_positive
        adv_mb_prob = predict_mushroom_body(clean_mb, adv_all)

        adv_frame = test.copy()
        inverse_numeric_features(
            fit, adv_positive, adv_frame, positive_positions,
            numeric_columns, mutable_columns,
        )
        adv_rf_prob = clean_rf.predict_proba(adv_frame[feature_names])[:, 1]
        evasion_results["Sparse Fruit Fly"][epsilon] = float(
            recall_score(y_test[positives], adv_mb_prob[positives] >= mb_threshold, zero_division=0)
        )
        evasion_results["Random Forest (PGD transfer)"][epsilon] = float(
            recall_score(y_test[positives], adv_rf_prob[positives] >= rf_threshold, zero_division=0)
        )

    # Poison 5% of all training rows, selected from the recurring positive class,
    # and flip those labels to zero without changing their features.
    candidate_positions = np.flatnonzero(
        (y_fit == 1) & (pd.to_numeric(fit["attack_frequency"], errors="coerce").to_numpy() > 1)
    )
    poison_count = max(1, math.ceil(len(fit) * POISON_FRACTION))
    if len(candidate_positions) < poison_count:
        raise ValueError(
            f"Only {len(candidate_positions)} recurring positive training rows are available; "
            f"{poison_count} are needed for a 5% fit-set poisoning rate."
        )
    rng = np.random.default_rng(SEED)
    poisoned_positions = rng.choice(candidate_positions, size=poison_count, replace=False)
    y_poisoned = y_fit.copy()
    y_poisoned[poisoned_positions] = 0

    poisoned_mb = fit_mushroom_body(x_fit, y_poisoned.astype(np.float32), x_fit.shape[1])
    poisoned_mb_prob = predict_mushroom_body(poisoned_mb, x_test)
    poisoned_rf = build_forest(feature_names)
    poisoned_rf.fit(fit[feature_names], y_poisoned)
    poisoned_rf_prob = poisoned_rf.predict_proba(test[feature_names])[:, 1]

    clean_auc_mb = auc(y_test, clean_mb_prob)
    poisoned_auc_mb = auc(y_test, poisoned_mb_prob)
    clean_auc_rf = auc(y_test, clean_rf_prob)
    poisoned_auc_rf = auc(y_test, poisoned_rf_prob)

    print("\nTHRESHOLD CALIBRATION (validation selected; metrics on clean test)")
    print(calibration_table.to_string(index=False, formatters={
        column: (lambda value: f"{value:.3f}")
        for column in ["Threshold", "Validation F1", "F1", "Precision", "Recall"]
    }))

    evasion_table = pd.DataFrame([
        {"Model": model_name, "Clean": values["clean"], **{
            f"eps={epsilon:g}": values[epsilon] for epsilon in PGD_EPSILONS
        }}
        for model_name, values in evasion_results.items()
    ])
    print("\nWHITE-BOX PGD EVASION (calibrated recall over positive test events)")
    print(evasion_table.to_string(index=False, formatters={
        column: (lambda value: f"{value:.3f}")
        for column in evasion_table.columns if column != "Model"
    }))

    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    x = list(PGD_EPSILONS)
    for model_name, style in [("Sparse Fruit Fly (white-box)", "o-"),
                              ("Random Forest (PGD transfer)", "s-")]:
        key = "Sparse Fruit Fly" if model_name.startswith("Sparse") else "Random Forest (PGD transfer)"
        axis.plot(x, [evasion_results[key][epsilon] for epsilon in PGD_EPSILONS],
                  style, linewidth=2, markersize=7, label=model_name)
    axis.set(title="White-box PGD evasion robustness",
             xlabel="L∞ perturbation budget ε (normalized feature units)", ylabel="Calibrated recall")
    axis.set_xticks(x)
    axis.set_ylim(0, 1.05)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(WHITEBOX_PLOT_PATH, dpi=160)
    plt.close(figure)

    breaking_epsilon = next((epsilon for epsilon in PGD_EPSILONS
                              if evasion_results["Sparse Fruit Fly"][epsilon] < 0.50), None)
    breaking_summary = (
        f"first drops below 50% recall at eps={breaking_epsilon:g}."
        if breaking_epsilon is not None
        else "does not drop below 50% recall within the tested epsilon range."
    )
    print(
        f"\nFit: {len(fit):,}; validation: {len(validation):,}; chronological test: "
        f"{len(test):,} events, {int(positives.sum()):,} positives."
    )
    print(f"PGD uses {PGD_STEPS} steps with STE through hard top-k WTA; attack_frequency remains immutable.")
    print(f"Sparse Fruit Fly {breaking_summary}")
    print(f"Poisoning ROC-AUC: Fruit Fly {clean_auc_mb:.3f} to {poisoned_auc_mb:.3f}; "
          f"Random Forest {clean_auc_rf:.3f} to {poisoned_auc_rf:.3f} "
          f"({poison_count}/{len(fit)} recurring positive fit labels flipped).")
    print(f"White-box chart saved to {WHITEBOX_PLOT_PATH}")
    RESULTS_PATH.write_text(json.dumps({
        "calibration": {
            "Sparse Fruit Fly": {"threshold": mb_threshold, "validation_f1": mb_validation_f1,
                                 "test_f1": mb_clean_metrics["F1"],
                                 "test_precision": mb_clean_metrics["Precision"],
                                 "test_recall": mb_clean_metrics["Recall"],
                                 "test_roc_auc": clean_auc_mb},
            "Random Forest": {"threshold": rf_threshold, "validation_f1": rf_validation_f1,
                              "test_f1": rf_clean_metrics["F1"],
                              "test_precision": rf_clean_metrics["Precision"],
                              "test_recall": rf_clean_metrics["Recall"],
                              "test_roc_auc": clean_auc_rf},
        },
        "pgd": {"epsilons": list(PGD_EPSILONS),
                "Sparse Fruit Fly": [evasion_results["Sparse Fruit Fly"][e] for e in PGD_EPSILONS],
                "Random Forest transfer": [evasion_results["Random Forest (PGD transfer)"][e]
                                           for e in PGD_EPSILONS]},
        "poisoning": {
            "poison_fraction": POISON_FRACTION,
            "poisoned_rows": int(poison_count),
            "fit_rows": int(len(fit)),
            "Sparse Fruit Fly": {"clean_roc_auc": clean_auc_mb, "poisoned_roc_auc": poisoned_auc_mb},
            "Random Forest": {"clean_roc_auc": clean_auc_rf, "poisoned_roc_auc": poisoned_auc_rf},
        },
        "holdout": {"rows": int(len(test)), "positive_rows": int(positives.sum()),
                    "start": str(test["event_date"].min().date()),
                    "end": str(test["event_date"].max().date())},
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
