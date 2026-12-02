"""Rule-based compliance alerts.

The thresholds below are EXAMPLE rules for the demo. In a real deployment
they would be set with the agency to match program and Medicaid requirements.
"""
from __future__ import annotations

import pandas as pd

from .data import TODAY

RULES = {
    "contact_overdue_days": 30,     # monthly contact expected
    "plan_expiring_days": 30,       # warn 30 days before a plan expires
    "missed_visits_alert": 2,       # repeated missed visits
}


def alerts(df: pd.DataFrame) -> pd.DataFrame:
    today = pd.Timestamp(TODAY)
    rows = []
    for _, r in df.iterrows():
        days_left = (r["plan_expires"] - today).days
        if days_left < 0:
            rows.append((r, "Critical", "Care plan expired",
                         f"Expired {-days_left} days ago - reassessment overdue"))
        elif days_left <= RULES["plan_expiring_days"]:
            rows.append((r, "Warning", "Care plan expiring",
                         f"Expires in {days_left} days - schedule reassessment"))
        if r["days_since_contact"] > RULES["contact_overdue_days"]:
            sev = "Critical" if r["days_since_contact"] > 60 else "Warning"
            rows.append((r, sev, "Monthly contact overdue",
                         f"Last contact {r['days_since_contact']} days ago"))
        if r["missed_visits_90d"] >= RULES["missed_visits_alert"]:
            rows.append((r, "Warning", "Repeated missed visits",
                         f"{r['missed_visits_90d']} missed visits in 90 days"))

    out = pd.DataFrame([{
        "Severity": sev, "Alert": alert, "Detail": detail,
        "Client ID": r["client_id"], "Client": r["name"],
        "Case manager": r["case_manager"], "Risk tier": r.get("risk_tier", ""),
    } for r, sev, alert, detail in rows])
    if out.empty:
        return out
    order = {"Critical": 0, "Warning": 1}
    return out.sort_values(["Severity", "Alert"], key=lambda s: s.map(order) if s.name == "Severity" else s)
