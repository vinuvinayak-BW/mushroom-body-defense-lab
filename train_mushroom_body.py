"""Train and compare a sparse WTA mushroom-body classifier and Random Forest.

Run from this folder with:
    pip install pandas scikit-learn torch
    python train_mushroom_body.py

Rows are split by date: the earliest 80% of distinct dates train the models,
and the latest 20% are held out. CVE identifiers and timestamps are not inputs.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from torch import nn


DATA_PATH = Path(__file__).with_name("org_attack_history.csv")
METRICS_PATH = Path(__file__).with_name("mushroom_body_metrics.json")
MODEL_PATH = Path(__file__).with_name("drosophila_mushroom_body.pt")
FOREST_PATH = Path(__file__).with_name("random_forest_baseline.joblib")
SEED = 42
TRAIN_FRACTION = 0.80
EPOCHS = 120
LEARNING_RATE = 0.02


class DrosophilaMushroomBody(nn.Module):
    """Sparse WTA mushroom body with persistent and fast MBON memory lobes."""

    def __init__(self, input_dim: int, seed: int = SEED):
        super().__init__()
        hidden_dim = input_dim * 20
        generator = torch.Generator().manual_seed(seed)
        projection = (torch.rand(input_dim, hidden_dim, generator=generator) < 0.10).float()
        self.register_buffer("projection", projection)
        self.hidden_dim = hidden_dim
        self.wta_k = max(1, math.ceil(hidden_dim * 0.05))
        # The slow lobe is trained on the 30-day repeat-breach target. The fast
        # lobe is a transient residual that learns online and decays toward zero.
        self.slow_mbon = nn.Linear(hidden_dim, 1)
        self.fast_mbon = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.fast_mbon.weight)
        nn.init.zeros_(self.fast_mbon.bias)

    @property
    def mbon(self) -> nn.Linear:
        """Backward-compatible name for the persistent trained readout."""
        return self.slow_mbon

    def kenyon_activations(self, x: torch.Tensor) -> torch.Tensor:
        """Return pre-WTA Kenyon Cell activities for a batch of inputs."""
        return x @ self.projection

    def kenyon_mask(self, x: torch.Tensor) -> torch.Tensor:
        """Return the binary FlyHash mask for the strict top 5% WTA cells."""
        activations = self.kenyon_activations(x)
        top_indices = torch.topk(activations, k=self.wta_k, dim=1).indices
        return torch.zeros_like(activations).scatter_(1, top_indices, 1.0)

    def hebbian_feedback_(
        self,
        active_indices: torch.Tensor | list[int],
        reward: float,
        learning_rate: float,
        slow_learning_rate: float = 0.003,
    ) -> None:
        """Update active fast and slow MBON synapses at separate consolidation rates."""
        if reward not in (-1, 1):
            raise ValueError("Hebbian reward must be +1 or -1.")
        if learning_rate <= 0 or slow_learning_rate < 0:
            raise ValueError("Fast learning rate must be positive and slow rate nonnegative.")
        indices = torch.as_tensor(active_indices, dtype=torch.long, device=self.slow_mbon.weight.device)
        if indices.numel() == 0:
            return
        if torch.any(indices < 0) or torch.any(indices >= self.hidden_dim):
            raise IndexError("Active Kenyon Cell index is outside the hidden layer.")
        with torch.no_grad():
            self.fast_mbon.weight[0, indices] += float(learning_rate) * float(reward)
            if slow_learning_rate:
                self.slow_mbon.weight[0, indices] += float(slow_learning_rate) * float(reward)

    def decay_fast_lobe_(self, elapsed_days: float, time_constant_days: float = 7.0) -> float:
        """Exponentially decay transient residual weights over event-time days."""
        if elapsed_days < 0 or time_constant_days <= 0:
            raise ValueError("Elapsed days must be nonnegative and time constant positive.")
        factor = math.exp(-float(elapsed_days) / float(time_constant_days))
        with torch.no_grad():
            self.fast_mbon.weight.mul_(factor)
            self.fast_mbon.bias.mul_(factor)
        return factor

    def _sparse_activities(self, x: torch.Tensor, straight_through: bool = False) -> torch.Tensor:
        activations = self.kenyon_activations(x)
        # Keep exactly the largest 5% per sample, zeroing all other activities.
        top_indices = torch.topk(activations, k=self.wta_k, dim=1).indices
        hard_mask = torch.zeros_like(activations).scatter_(1, top_indices, 1.0)
        if straight_through:
            threshold = torch.topk(activations, k=self.wta_k, dim=1).values[:, -1:]
            soft_mask = torch.sigmoid((activations - threshold) / 0.5)
            # Hard top-k values in the forward pass; smooth surrogate gradients
            # through the mask in the backward pass.
            mask = hard_mask + soft_mask - soft_mask.detach()
        else:
            mask = hard_mask
        return activations * mask

    def forward_lobes(
        self, x: torch.Tensor, straight_through: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (fast risk logits, slow persistent risk logits)."""
        sparse_activities = self._sparse_activities(x, straight_through=straight_through)
        slow_logits = self.slow_mbon(sparse_activities).squeeze(1)
        fast_residual = self.fast_mbon(sparse_activities).squeeze(1)
        return slow_logits + fast_residual, slow_logits

    def forward(self, x: torch.Tensor, straight_through: bool = False) -> torch.Tensor:
        # Standard training and evaluation remain anchored to the slow 30-day lobe.
        _, slow_logits = self.forward_lobes(x, straight_through=straight_through)
        return slow_logits


def chronological_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = data.copy()
    data["event_date"] = pd.to_datetime(data["event_date"], errors="raise")
    distinct_dates = np.array(sorted(data["event_date"].unique()))
    if len(distinct_dates) < 2:
        raise ValueError("At least two distinct event dates are required for a time split.")
    split_index = min(max(int(len(distinct_dates) * TRAIN_FRACTION), 1), len(distinct_dates) - 1)
    cutoff = pd.Timestamp(distinct_dates[split_index])
    # Purge the 30-day label horizon at the boundary to stop training labels
    # from depending on events inside the test period. Also drop right-censored
    # test rows whose full 30-day outcome window is not present in the CSV.
    horizon = pd.Timedelta(days=30)
    data_end = data["event_date"].max()
    train = data.loc[data["event_date"] < cutoff - horizon].copy()
    test = data.loc[
        (data["event_date"] >= cutoff)
        & (data["event_date"] <= data_end - horizon)
    ].copy()
    if train.empty or test.empty:
        raise ValueError("Chronological split produced an empty train or test set.")
    return train, test


def calibration_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reserve the latest 20% of training dates for threshold calibration."""
    distinct_dates = np.array(sorted(pd.to_datetime(train["event_date"]).unique()))
    if len(distinct_dates) < 2:
        raise ValueError("At least two training dates are required for calibration.")
    split_index = min(max(int(len(distinct_dates) * 0.80), 1), len(distinct_dates) - 1)
    validation_start = pd.Timestamp(distinct_dates[split_index])
    # Remove the 30-day target horizon before validation from model fitting.
    fit = train.loc[train["event_date"] < validation_start - pd.Timedelta(days=30)].copy()
    validation = train.loc[train["event_date"] >= validation_start].copy()
    if fit.empty or validation.empty:
        raise ValueError("Calibration split produced an empty fit or validation set.")
    return fit, validation


def prepare_features(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    # IDs, raw timestamps, and the target are explicitly excluded.
    excluded = {"cve_id", "event_date", "re_exploited_30d"}
    feature_names = [column for column in train.columns if column not in excluded]
    numeric = [column for column in feature_names if pd.api.types.is_numeric_dtype(train[column])]
    categorical = [column for column in feature_names if column not in numeric]

    train_x = train[feature_names].copy()
    test_x = test[feature_names].copy()
    for column in numeric:
        train_x[column] = pd.to_numeric(train_x[column], errors="coerce")
        test_x[column] = pd.to_numeric(test_x[column], errors="coerce")
        median = train_x[column].median()
        if pd.isna(median):
            median = 0.0
        train_x[column] = train_x[column].fillna(median)
        test_x[column] = test_x[column].fillna(median)
        mean = train_x[column].mean()
        std = train_x[column].std(ddof=0)
        if not np.isfinite(std) or std == 0:
            std = 1.0
        train_x[column] = (train_x[column] - mean) / std
        test_x[column] = (test_x[column] - mean) / std

    # One-hot schema is learned from training rows only; unseen test categories
    # are ignored and cannot affect learned feature dimensions.
    train_parts = [train_x[numeric].astype(float)] if numeric else []
    test_parts = [test_x[numeric].astype(float)] if numeric else []
    if categorical:
        train_cat = pd.get_dummies(train_x[categorical].fillna("Unknown").astype(str), dtype=float)
        test_cat = pd.get_dummies(test_x[categorical].fillna("Unknown").astype(str), dtype=float)
        test_cat = test_cat.reindex(columns=train_cat.columns, fill_value=0.0)
        train_parts.append(train_cat)
        test_parts.append(test_cat)
    x_train = pd.concat(train_parts, axis=1).to_numpy(dtype=np.float32)
    x_test = pd.concat(test_parts, axis=1).to_numpy(dtype=np.float32)
    return x_train, x_test, feature_names


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    data = pd.read_csv(DATA_PATH)
    required = {"event_date", "cve_id", "re_exploited_30d"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    data["re_exploited_30d"] = pd.to_numeric(data["re_exploited_30d"], errors="raise").astype(int)
    if not set(data["re_exploited_30d"].unique()).issubset({0, 1}):
        raise ValueError("re_exploited_30d must contain only binary values 0 and 1.")

    train, test = chronological_split(data)
    fit, validation = calibration_split(train)
    x_train, x_test, feature_names = prepare_features(fit, test)
    y_train = fit["re_exploited_30d"].to_numpy(dtype=np.float32)
    y_test = test["re_exploited_30d"].to_numpy(dtype=np.int64)

    # Standard Random Forest baseline with the same features and chronological split.
    categorical = [c for c in feature_names if not pd.api.types.is_numeric_dtype(fit[c])]
    numeric = [c for c in feature_names if c not in categorical]
    transformers = []
    if numeric:
        transformers.append(("numeric", SimpleImputer(strategy="median"), numeric))
    if categorical:
        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        except TypeError:  # scikit-learn before 1.2
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=True)
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", encoder),
        ]), categorical))
    preprocessor = ColumnTransformer(transformers)
    forest = Pipeline([
        ("features", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300, random_state=SEED, class_weight="balanced_subsample",
            min_samples_leaf=2, n_jobs=-1,
        )),
    ])
    forest.fit(fit[feature_names], y_train.astype(int))
    joblib.dump(forest, FOREST_PATH)
    rf_prob = forest.predict_proba(test[feature_names])[:, 1]
    rf_pred = (rf_prob >= 0.5).astype(int)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DrosophilaMushroomBody(x_train.shape[1]).to(device)
    tx_train = torch.tensor(x_train, dtype=torch.float32, device=device)
    ty_train = torch.tensor(y_train, dtype=torch.float32, device=device)
    tx_test = torch.tensor(x_test, dtype=torch.float32, device=device)
    positive = float(y_train.sum())
    negative = float(len(y_train) - positive)
    pos_weight = torch.tensor([negative / max(positive, 1.0)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.mbon.parameters(), lr=LEARNING_RATE)
    model.train()
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        logits = model(tx_train)
        loss = loss_fn(logits, ty_train)
        loss.backward()
        optimizer.step()

    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "input_dim": x_train.shape[1],
            "feature_names": feature_names,
            "seed": SEED,
            "epochs": EPOCHS,
        },
        MODEL_PATH,
    )
    model.to(device)

    model.eval()
    with torch.no_grad():
        mb_prob = torch.sigmoid(model(tx_test)).cpu().numpy()
    mb_pred = (mb_prob >= 0.5).astype(int)

    def scores(y_true: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> dict:
        auc = roc_auc_score(y_true, probabilities) if len(np.unique(y_true)) == 2 else None
        return {"f1": float(f1_score(y_true, predictions, zero_division=0)), "roc_auc": auc}

    results = {
        "data_file": DATA_PATH.name,
        "saved_model_artifacts": [MODEL_PATH.name, FOREST_PATH.name],
        "split": {
            "method": "chronological by distinct event_date",
            "train_fraction_target": TRAIN_FRACTION,
            "train_rows": len(fit),
            "validation_rows": len(validation),
            "validation_start": str(validation["event_date"].min().date()),
            "test_rows": len(test),
            "train_end": str(train["event_date"].max().date()),
            "test_start": str(test["event_date"].min().date()),
        },
        "input_features": feature_names,
        "identifier_and_timestamp_columns_dropped": ["cve_id", "event_date"],
        "target": "re_exploited_30d",
        "test_positive_rate": float(y_test.mean()),
        "models": {
            "DrosophilaMushroomBody": scores(y_test, mb_pred, mb_prob),
            "RandomForest": scores(y_test, rf_pred, rf_prob),
        },
        "architecture": {
            "projection": "fixed binary random matrix",
            "hidden_expansion": 20,
            "projection_density": 0.10,
            "wta_fraction": 0.05,
            "activation": "strict top-k WTA; no ReLU",
            "trainable_output": "slow persistent MBON plus fast decaying residual lobe",
            "fast_memory_time_constant_days": 7,
            "slow_memory_target_days": 30,
            "loss": "BCEWithLogitsLoss",
            "epochs": EPOCHS,
            "device": str(device),
        },
    }
    METRICS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nMetrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
