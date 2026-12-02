"""Synthetic data generator for CareCompass.

Every person, name and record here is randomly generated. No real client
data is used anywhere in this project.

Two datasets are produced:
  * history  - past client-periods WITH a known 90-day hospitalization outcome
               (used to train and evaluate the model)
  * caseload - today's active clients WITHOUT an outcome (what the model scores)
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

TODAY = dt.date(2026, 12, 3)

PROGRAMS = [
    "DDA Services",
    "Community Options Waiver",
    "Community First Choice",
    "Supported Employment",
    "Housing Support",
]

COUNTIES = [
    "Prince George's", "Montgomery", "Anne Arundel", "Baltimore County",
    "Baltimore City", "Howard", "Charles", "Frederick",
]

FIRST = [
    "Amara", "Marcus", "Linda", "Jose", "Grace", "Tyrone", "Mei", "Samuel",
    "Fatima", "Robert", "Aisha", "Daniel", "Rosa", "Kevin", "Nia", "Thomas",
    "Yusuf", "Patricia", "Andre", "Helen", "Omar", "Denise", "Carlos", "Joyce",
]
LAST = [
    "Johnson", "Okafor", "Nguyen", "Williams", "Rivera", "Brown", "Patel",
    "Davis", "Mensah", "Thompson", "Garcia", "Harris", "Kim", "Jackson",
    "Lewis", "Adeyemi", "Robinson", "Clark", "Walker", "Hall",
]

# Demo staff accounts (fictional). A case manager sees only their caseload.
USERS = {
    "Supervisor - D. Mitchell": {"role": "supervisor", "cm_id": None},
    "Case Manager - A. Brooks": {"role": "case_manager", "cm_id": "CM01"},
    "Case Manager - J. Ellis": {"role": "case_manager", "cm_id": "CM02"},
    "Case Manager - R. Owens": {"role": "case_manager", "cm_id": "CM03"},
    "Case Manager - S. Park": {"role": "case_manager", "cm_id": "CM04"},
    "Case Manager - T. Greene": {"role": "case_manager", "cm_id": "CM05"},
}
CM_NAMES = {v["cm_id"]: k.split(" - ")[1] for k, v in USERS.items() if v["cm_id"]}

FEATURES_NUM = [
    "age", "chronic_conditions", "medications", "er_visits_6m",
    "prior_hospitalization_12m", "missed_visits_90d", "days_since_contact",
]
FEATURES_BIN = ["lives_alone", "has_caregiver", "housing_unstable", "uses_mobility_aid"]
FEATURES_CAT = ["program"]


def _client_features(rng: np.random.Generator, n: int) -> pd.DataFrame:
    program = rng.choice(PROGRAMS, size=n, p=[0.30, 0.25, 0.20, 0.13, 0.12])
    age = np.where(
        np.isin(program, ["Community Options Waiver", "Community First Choice"]),
        rng.normal(72, 10, n),
        rng.normal(41, 14, n),
    ).clip(18, 98).round().astype(int)

    chronic = rng.poisson(1.2 + (age - 18) / 25, n).clip(0, 9)
    meds = (chronic * 1.6 + rng.poisson(1.5, n)).round().astype(int).clip(0, 18)
    er = rng.poisson(0.25 + 0.15 * chronic, n).clip(0, 8)
    prior_hosp = rng.binomial(1, (0.08 + 0.05 * chronic).clip(0, 0.7), n)
    missed = rng.poisson(0.6, n).clip(0, 6)
    lives_alone = rng.binomial(1, np.where(age > 65, 0.45, 0.25), n)
    has_caregiver = rng.binomial(1, np.where(lives_alone == 1, 0.35, 0.75), n)
    housing_unstable = rng.binomial(1, np.where(program == "Housing Support", 0.55, 0.08), n)
    mobility = rng.binomial(1, (0.05 + (age - 18) / 120).clip(0, 0.8), n)
    days_contact = rng.gamma(2.0, 11.0, n).round().astype(int).clip(0, 120)

    return pd.DataFrame({
        "program": program,
        "age": age,
        "county": rng.choice(COUNTIES, n),
        "chronic_conditions": chronic,
        "medications": meds,
        "er_visits_6m": er,
        "prior_hospitalization_12m": prior_hosp,
        "missed_visits_90d": missed,
        "days_since_contact": days_contact,
        "lives_alone": lives_alone,
        "has_caregiver": has_caregiver,
        "housing_unstable": housing_unstable,
        "uses_mobility_aid": mobility,
    })


def _true_risk(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Hidden 'ground truth' process the model has to learn."""
    z = (
        -3.6
        + 0.022 * (df["age"] - 50)
        + 0.30 * df["chronic_conditions"]
        + 0.55 * df["er_visits_6m"]
        + 0.90 * df["prior_hospitalization_12m"]
        + 0.35 * df["missed_visits_90d"]
        + 0.012 * df["days_since_contact"]
        + 0.45 * df["lives_alone"] * (1 - df["has_caregiver"])
        + 0.60 * df["housing_unstable"]
        + 0.04 * df["medications"]
        + rng.normal(0, 0.5, len(df))
    )
    return 1 / (1 + np.exp(-z))


def make_history(n: int = 4000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = _client_features(rng, n)
    df["hospitalized_90d"] = rng.binomial(1, _true_risk(df, rng))
    return df


def make_caseload(n: int = 450, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = _client_features(rng, n)

    df.insert(0, "client_id", [f"BLH-{10000 + i}" for i in range(n)])
    df.insert(1, "name", [f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(n)])
    df.insert(2, "cm_id", rng.choice(list(CM_NAMES), n))
    df["case_manager"] = df["cm_id"].map(CM_NAMES)

    today = pd.Timestamp(TODAY)
    df["last_contact"] = today - pd.to_timedelta(df["days_since_contact"], unit="D")
    df["last_reassessment"] = today - pd.to_timedelta(rng.integers(20, 420, n), unit="D")
    df["plan_expires"] = df["last_reassessment"] + pd.Timedelta(days=365)
    df["next_visit"] = today + pd.to_timedelta(rng.integers(0, 30, n), unit="D")
    return df
