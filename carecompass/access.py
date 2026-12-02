"""Role-based access control.

All screens get client data ONLY through `visible_clients`, so a case manager
can never see records outside their caseload - the filter is applied at the
data layer, not just hidden in the UI.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from .data import USERS


def visible_clients(user: str, df: pd.DataFrame) -> pd.DataFrame:
    info = USERS[user]
    if info["role"] == "supervisor":
        return df
    return df[df["cm_id"] == info["cm_id"]]


def can_view(user: str, client_row: pd.Series) -> bool:
    info = USERS[user]
    return info["role"] == "supervisor" or client_row["cm_id"] == info["cm_id"]


def log_access(log: list, user: str, client_id: str, allowed: bool) -> None:
    log.append({
        "Time": dt.datetime.now().strftime("%H:%M:%S"),
        "User": user,
        "Client ID": client_id,
        "Result": "Allowed" if allowed else "DENIED",
    })
