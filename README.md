# 🧭 CareCompass

**AI-assisted case management dashboard for community-based care agencies.**

CareCompass helps case managers see which clients may need a check-in, what's driving that risk, and which compliance deadlines are slipping, while keeping client data locked down to the people who are allowed to see it.

> 🔒 **All data in this project is synthetic.** Every client, name and record is randomly generated. No real protected health information (PHI) is used.

![CareCompass client profile](screenshot.png)

## Features

| Tab | What it does |
|---|---|
| **Overview** | Caseload size, high-risk clients, critical alerts, upcoming visits, and caseload balance across case managers (supervisor view). |
| **Risk watchlist** | Ranks clients by estimated 90-day hospitalization risk, with the top reasons in plain English (e.g. *"3 ER visits in last 6 months; no contact in 46 days"*). |
| **Compliance alerts** | Flags expired or expiring care plans, overdue monthly contacts, and repeated missed visits. Exportable to CSV. |
| **Client profile** | One client's details, risk score, and a chart of which factors push their risk up or down. |
| **Model & fairness** | Test-set performance, comparison against a baseline and a more complex model, and a fairness check across age groups and programs. |
| **Access & privacy** | Role-based access control and an audit log of every client-profile view, including denied attempts. |

## How it works

```
Synthetic history (4,000 past client records with known outcomes)
        │
        ▼
  Train + evaluate model (scikit-learn logistic regression)
        │
        ▼
Score today's caseload (450 clients) ──► plain-English reasons per client
        │
        ▼
Role-based access filter ──► Streamlit dashboard
```

**Why logistic regression?** It performed as well as gradient boosting on this data (ROC AUC ≈ 0.80 vs 0.79), and every score breaks down into per-factor contributions that a case manager can read and question. In human services, being able to explain a score matters more than a small accuracy gain.

**Threshold choice.** "High" risk = the riskiest ~20% of clients, so the watchlist stays a manageable size. Lowering the bar catches more people but adds false alarms. That's a call for the agency to make, not the model.

**Fairness finding.** The model catches fewer at-risk *younger* clients and *Supported Employment* clients, because their overall risk is lower and one agency-wide cutoff rarely flags them. Possible fixes: per-program thresholds or a separate model for younger clients, reviewed with staff before going live.

## Privacy & ethics by design

- **Role-based access at the data layer:** every screen gets client data through one function (`carecompass/access.py`), so case managers only ever receive their own clients' records.
- **Audit logging:** profile views, including denied ones, are recorded.
- **Minimum necessary data:** the model doesn't use names, addresses or diagnoses.
- **Human in the loop:** scores prompt outreach. They never deny or change services.

## Run it locally

```bash
git clone https://github.com/NurullokhM06/carecompass.git
cd carecompass
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. Use the sidebar to switch between the supervisor and case manager accounts.

## Deploy free (shareable link)

1. Push this folder to a public GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click **Create app**.
3. Pick the repo, branch `main`, main file `app.py`, then **Deploy**.

## Project structure

```
app.py                     Streamlit dashboard
carecompass/data.py        Synthetic data generator (clients, staff, history)
carecompass/model.py       Training, evaluation, fairness check, explanations
carecompass/compliance.py  Rule-based compliance alerts (example thresholds)
carecompass/access.py      Role-based access control + audit log
```

## Limitations & next steps

- Synthetic data follows patterns I designed. Real records would be messier and need a cleaning and integration pipeline first.
- Compliance thresholds are examples and would be set to match actual program and Medicaid requirements.
- Demo sign-in is a dropdown. A real deployment would use the agency's identity provider (SSO), encryption, and HIPAA-compliant hosting.
- Next: per-program thresholds, model monitoring over time, and an LLM-assisted visit-note drafting tool with human review.

---
Built by **Nurullokh Mullajonov** · [LinkedIn](https://linkedin.com/in/NurullokhMullajonov) · [GitHub](https://github.com/NurullokhM06)
