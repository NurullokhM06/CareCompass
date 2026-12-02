"""Risk model: predicts 90-day hospitalization risk and explains each score.

A logistic regression is used on purpose: every score can be broken down
into per-factor contributions that a case manager can read in plain English.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import FEATURES_BIN, FEATURES_CAT, FEATURES_NUM

FEATURES = FEATURES_NUM + FEATURES_BIN + FEATURES_CAT
TARGET = "hospitalized_90d"

# Plain-English phrasing for the factors that raise risk.
REASONS = {
    "age": lambda r: f"age {r['age']}",
    "chronic_conditions": lambda r: f"{r['chronic_conditions']} chronic conditions",
    "medications": lambda r: f"{r['medications']} medications",
    "er_visits_6m": lambda r: f"{r['er_visits_6m']} ER visit(s) in last 6 months",
    "prior_hospitalization_12m": lambda r: "hospitalized in the past year",
    "missed_visits_90d": lambda r: f"{r['missed_visits_90d']} missed visit(s) in 90 days",
    "days_since_contact": lambda r: f"no contact in {r['days_since_contact']} days",
    "lives_alone": lambda r: "lives alone",
    "has_caregiver": lambda r: "no caregiver" if not r["has_caregiver"] else "has a caregiver",
    "housing_unstable": lambda r: "unstable housing",
    "uses_mobility_aid": lambda r: "uses a mobility aid",
}


LABELS = {
    "age": "Age", "chronic_conditions": "Chronic conditions", "medications": "Medications",
    "er_visits_6m": "ER visits (6 mo)", "prior_hospitalization_12m": "Hospitalized (past year)",
    "missed_visits_90d": "Missed visits (90 days)", "days_since_contact": "Days since last contact",
    "lives_alone": "Lives alone", "has_caregiver": "Has a caregiver",
    "housing_unstable": "Unstable housing", "uses_mobility_aid": "Uses mobility aid",
}


def friendly(feature: str) -> str:
    if feature.startswith("program_"):
        return "Program: " + feature.removeprefix("program_")
    return LABELS.get(feature, feature)


@dataclass
class TrainedModel:
    pipeline: Pipeline
    threshold: float
    metrics: dict
    comparison: pd.DataFrame
    fairness: pd.DataFrame
    coefficients: pd.DataFrame


def _build_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), FEATURES_NUM + FEATURES_BIN),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), FEATURES_CAT),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, C=1.0))])


def _age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, [17, 39, 64, 120], labels=["18-39", "40-64", "65+"]).astype(str)


def train(history: pd.DataFrame, seed: int = 0) -> TrainedModel:
    X, y = history[FEATURES], history[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)

    pipe = _build_pipeline().fit(X_tr, y_tr)
    p = pipe.predict_proba(X_te)[:, 1]

    # Flag the top ~20% riskiest clients: a workload a care team can act on.
    threshold = float(np.quantile(p, 0.80))
    pred = (p >= threshold).astype(int)

    metrics = {
        "train_rows": len(X_tr),
        "test_rows": len(X_te),
        "base_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y_te, p)),
        "pr_auc": float(average_precision_score(y_te, p)),
        "precision": float(precision_score(y_te, pred)),
        "recall": float(recall_score(y_te, pred)),
        "threshold": threshold,
    }

    # Compare against a no-skill baseline and a more complex model.
    rows = []
    for name, model in [
        ("Baseline (no skill)", DummyClassifier(strategy="prior")),
        ("Logistic regression (used)", None),
        ("Gradient boosting", Pipeline([("pre", _build_pipeline().named_steps["pre"]),
                                        ("clf", GradientBoostingClassifier(random_state=seed))])),
    ]:
        if model is None:
            pp = p
        else:
            pp = model.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        rows.append({"Model": name, "ROC AUC": roc_auc_score(y_te, pp),
                     "PR AUC": average_precision_score(y_te, pp)})
    comparison = pd.DataFrame(rows)

    # Fairness check: does the model catch at-risk clients equally across groups?
    te = X_te.copy()
    te["y"], te["pred"] = y_te.values, pred
    te["Age group"] = _age_band(te["age"])
    frames = []
    for col, label in [("Age group", "Age group"), ("program", "Program")]:
        for g, d in te.groupby(col):
            frames.append({
                "Dimension": label, "Group": g, "Clients": len(d),
                "Actual rate": d["y"].mean(),
                "Flagged rate": d["pred"].mean(),
                "Recall": recall_score(d["y"], d["pred"], zero_division=0),
                "Precision": precision_score(d["y"], d["pred"], zero_division=0),
            })
    fairness = pd.DataFrame(frames)

    names = pipe.named_steps["pre"].get_feature_names_out()
    coefs = pd.DataFrame({
        "feature": [n.split("__", 1)[1] for n in names],
        "weight": pipe.named_steps["clf"].coef_[0],
    })
    coefs["factor"] = coefs["feature"].map(friendly)
    coefs = coefs.sort_values("weight", ascending=False)

    return TrainedModel(pipe, threshold, metrics, comparison, fairness, coefs)


def score(model: TrainedModel, caseload: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adds risk score, risk tier, and top-3 plain-English reasons.

    Returns (scored caseload, per-client factor contributions)."""
    out = caseload.copy()
    pipe = model.pipeline
    out["risk"] = pipe.predict_proba(out[FEATURES])[:, 1]
    out["risk_tier"] = np.select(
        [out["risk"] >= model.threshold, out["risk"] >= model.threshold * 0.6],
        ["High", "Medium"], "Low",
    )

    # Per-client contribution = standardized value x coefficient.
    Z = pipe.named_steps["pre"].transform(out[FEATURES])
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    names = [n.split("__", 1)[1] for n in pipe.named_steps["pre"].get_feature_names_out()]
    contrib = pd.DataFrame(Z * pipe.named_steps["clf"].coef_[0], columns=names, index=out.index)

    reasons = []
    for idx, row in out.iterrows():
        c = contrib.loc[idx]
        top = [f for f in c.sort_values(ascending=False).index if c[f] > 0.15 and f in REASONS][:3]
        reasons.append("; ".join(REASONS[f](row) for f in top) or "no major risk factors")
    out["why"] = reasons
    return out, contrib
