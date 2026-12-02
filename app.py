"""CareCompass - AI-assisted case management dashboard (demo).

All data is synthetic. Run with:  streamlit run app.py
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from carecompass.access import can_view, log_access, visible_clients
from carecompass.compliance import RULES, alerts
from carecompass.data import TODAY, USERS, make_caseload, make_history
from carecompass.model import friendly, score, train

st.set_page_config(page_title="CareCompass", page_icon="🧭", layout="wide")

TIER_COLORS = {"High": "#d64545", "Medium": "#e8a33d", "Low": "#3a9d6e"}


@st.cache_resource(show_spinner="Training risk model on synthetic history...")
def load():
    model = train(make_history())
    caseload, contrib = score(model, make_caseload())
    return model, caseload, contrib


model, caseload, contributions = load()
if "access_log" not in st.session_state:
    st.session_state.access_log = []

# ---------------- Sidebar: sign-in ----------------
with st.sidebar:
    st.title("🧭 CareCompass")
    st.caption("AI-assisted case management")
    user = st.selectbox("Signed in as (demo accounts)", list(USERS))
    role = USERS[user]["role"]
    st.info(
        "**Supervisor** view: all clients across the agency."
        if role == "supervisor"
        else "**Case manager** view: only clients on your own caseload."
    )
    st.divider()
    st.caption(f"Data as of {TODAY:%b %d, %Y}")
    st.warning("All clients and records are **synthetic**. No real PHI is used.", icon="🔒")

clients = visible_clients(user, caseload)
my_alerts = alerts(clients)

st.title("CareCompass")
st.caption(f"{user} · {len(clients)} clients visible")

tab_overview, tab_risk, tab_alerts, tab_client, tab_model, tab_access = st.tabs(
    ["Overview", "Risk watchlist", "Compliance alerts", "Client profile", "Model & fairness", "Access & privacy"]
)

# ---------------- Overview ----------------
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active clients", len(clients))
    c2.metric("High-risk clients", int((clients["risk_tier"] == "High").sum()))
    c3.metric("Critical alerts", int((my_alerts["Severity"] == "Critical").sum()) if len(my_alerts) else 0)
    c4.metric("Visits next 7 days",
              int((clients["next_visit"] <= pd.Timestamp(TODAY) + pd.Timedelta(days=7)).sum()))

    left, right = st.columns(2)
    by_prog = clients.groupby(["program", "risk_tier"]).size().reset_index(name="clients")
    left.plotly_chart(
        px.bar(by_prog, x="clients", y="program", color="risk_tier", orientation="h",
               color_discrete_map=TIER_COLORS, title="Clients by program and risk tier",
               labels={"program": "", "clients": "Clients", "risk_tier": "Risk tier"},
               category_orders={"risk_tier": ["High", "Medium", "Low"]}),
        width="stretch",
    )
    if role == "supervisor":
        by_cm = clients.groupby("case_manager").agg(
            clients=("client_id", "count"),
            high_risk=("risk_tier", lambda s: (s == "High").sum()),
        ).reset_index()
        right.plotly_chart(
            px.bar(by_cm.rename(columns={"clients": "All clients", "high_risk": "High risk"}),
                   x="case_manager", y=["All clients", "High risk"], barmode="group",
                   title="Caseload balance by case manager",
                   labels={"case_manager": "", "value": "Clients", "variable": ""}),
            width="stretch",
        )
    else:
        if len(my_alerts):
            right.plotly_chart(
                px.histogram(my_alerts, x="Alert", color="Severity",
                             color_discrete_map={"Critical": "#d64545", "Warning": "#e8a33d"},
                             title="My open alerts"),
                width="stretch",
            )

# ---------------- Risk watchlist ----------------
with tab_risk:
    st.subheader("Who may need a check-in this week")
    st.caption(
        "Estimated chance of a hospitalization in the next 90 days, with the main reasons. "
        "This is a prompt for outreach, **not** a decision. Case managers stay in charge."
    )
    tiers = st.multiselect("Risk tier", ["High", "Medium", "Low"], default=["High"])
    prog = st.multiselect("Program", sorted(clients["program"].unique()))
    view = clients[clients["risk_tier"].isin(tiers)]
    if prog:
        view = view[view["program"].isin(prog)]
    view = view.sort_values("risk", ascending=False).assign(risk=lambda d: (d["risk"] * 100).round())
    st.dataframe(
        view[["client_id", "name", "program", "case_manager", "risk", "risk_tier", "why", "next_visit"]]
        .rename(columns={"client_id": "Client ID", "name": "Client", "program": "Program",
                         "case_manager": "Case manager", "risk": "90-day risk", "risk_tier": "Tier",
                         "why": "Why flagged", "next_visit": "Next visit"}),
        column_config={
            "90-day risk": st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100),
            "Next visit": st.column_config.DateColumn(format="MMM D"),
            "Why flagged": st.column_config.TextColumn(width="large"),
        },
        hide_index=True, width="stretch",
    )
    st.caption(f"{len(view)} clients shown.")

# ---------------- Compliance alerts ----------------
with tab_alerts:
    st.subheader("Compliance alerts")
    st.caption(
        f"Example rules: monthly contact (>{RULES['contact_overdue_days']} days flagged), "
        f"care plan renewal ({RULES['plan_expiring_days']}-day warning), "
        f"{RULES['missed_visits_alert']}+ missed visits. Thresholds would be set with the agency."
    )
    if my_alerts.empty:
        st.success("No open alerts.")
    else:
        sev = st.radio("Show", ["All", "Critical", "Warning"], horizontal=True)
        shown = my_alerts if sev == "All" else my_alerts[my_alerts["Severity"] == sev]
        st.dataframe(shown, hide_index=True, width="stretch")
        st.download_button("Download alerts (CSV)", shown.to_csv(index=False), "alerts.csv")

# ---------------- Client profile ----------------
with tab_client:
    st.subheader("Client profile")
    st.caption("Try a client ID from another case manager's caseload to see access control in action.")
    default = clients.sort_values("risk", ascending=False)["client_id"].iloc[0] if len(clients) else ""
    cid = st.text_input("Client ID", value=default).strip().upper()
    match = caseload[caseload["client_id"] == cid]
    if cid and match.empty:
        st.error("No client with that ID.")
    elif cid:
        row = match.iloc[0]
        allowed = can_view(user, row)
        log_key = (user, cid)
        if st.session_state.get("_last_logged") != log_key:
            log_access(st.session_state.access_log, user, cid, allowed)
            st.session_state._last_logged = log_key
        if not allowed:
            st.error("🔒 Access denied. This client is not on your caseload. The attempt has been logged.")
        else:
            a, b = st.columns([1, 1])
            with a:
                st.markdown(f"### {row['name']}")
                st.markdown(
                    f"**{row['client_id']}** · {row['program']} · {row['county']} County  \n"
                    f"Age {row['age']} · Case manager: {row['case_manager']}"
                )
                st.metric("90-day hospitalization risk", f"{row['risk']:.0%}", row["risk_tier"],
                          delta_color="off")
                st.markdown(f"**Why:** {row['why']}")
                st.markdown(
                    f"- Last contact: {row['last_contact']:%b %d} ({row['days_since_contact']} days ago)\n"
                    f"- Care plan expires: {row['plan_expires']:%b %d, %Y}\n"
                    f"- Next visit: {row['next_visit']:%b %d}\n"
                    f"- Lives alone: {'Yes' if row['lives_alone'] else 'No'} · "
                    f"Caregiver: {'Yes' if row['has_caregiver'] else 'No'} · "
                    f"Housing unstable: {'Yes' if row['housing_unstable'] else 'No'}"
                )
            with b:
                contrib = contributions.loc[match.index[0]]
                contrib = contrib[contrib.abs() > 0.05].sort_values()
                contrib.index = [friendly(f) for f in contrib.index]
                fig = px.bar(
                    x=contrib.values, y=contrib.index, orientation="h",
                    color=contrib.values > 0,
                    color_discrete_map={True: "#d64545", False: "#3a9d6e"},
                    labels={"x": "Pushes risk down  ←  →  pushes risk up", "y": ""},
                    title="What is driving this score",
                )
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, width="stretch")
            client_alerts = my_alerts[my_alerts["Client ID"] == cid] if len(my_alerts) else my_alerts
            if len(client_alerts):
                st.warning("Open alerts: " + "; ".join(client_alerts["Alert"] + " (" + client_alerts["Detail"] + ")"))

# ---------------- Model & fairness ----------------
with tab_model:
    m = model.metrics
    st.subheader("How well does the model work?")
    st.caption(
        f"Trained on {m['train_rows']:,} past synthetic client records, tested on {m['test_rows']:,} "
        f"records it never saw. {m['base_rate']:.0%} of those clients were hospitalized within 90 days."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("ROC AUC", f"{m['roc_auc']:.2f}", help="0.5 = coin flip, 1.0 = perfect")
    c2.metric("Precision of 'High' flags", f"{m['precision']:.0%}",
              help="Of clients flagged High, how many were actually hospitalized")
    c3.metric("Recall", f"{m['recall']:.0%}",
              help="Of clients who were hospitalized, how many we flagged as High")
    st.markdown(
        "The **High** tier is set to the riskiest ~20% of clients so the watchlist stays a "
        "manageable size for case managers. Lowering the bar would catch more people but create more "
        "false alarms. That trade-off is a decision for the agency, not the model."
    )

    l, r = st.columns(2)
    l.markdown("**Model comparison**")
    l.dataframe(model.comparison.round(3), hide_index=True, width="stretch")
    l.caption("The simple, explainable model performs as well as the more complex one, so we use the explainable one.")
    coefs = model.coefficients.copy()
    r.plotly_chart(px.bar(coefs.sort_values("weight"), x="weight", y="factor", orientation="h",
                          title="What the model learned",
                          labels={"weight": "Lowers risk  ←  →  raises risk", "factor": ""}),
                   width="stretch")

    st.subheader("Fairness check")
    st.caption("Does the model catch at-risk clients equally well across groups? (Recall = share of hospitalized clients we flagged.)")
    fair = st.radio("Group by", ["Age group", "Program"], horizontal=True)
    fd = model.fairness[model.fairness["Dimension"] == fair]
    st.plotly_chart(px.bar(fd, x="Group", y=["Recall", "Precision"], barmode="group", range_y=[0, 1],
                           labels={"Group": "", "value": "Score", "variable": ""}),
                    width="stretch")
    st.dataframe(fd.drop(columns="Dimension").round(2), hide_index=True, width="stretch")
    st.info(
        "**Finding:** recall is much lower for younger clients and for Supported Employment. "
        "Their overall risk is lower, so a single agency-wide cutoff rarely flags them, even when they "
        "do end up in the hospital. **Next steps** would be per-program thresholds or a separate model "
        "for younger clients, and reviewing this with staff before anything goes live.",
        icon="⚖️",
    )

# ---------------- Access & privacy ----------------
with tab_access:
    st.subheader("Access & privacy")
    st.markdown(
        "- **Role-based access:** every screen pulls data through one access-control function, so case "
        "managers only ever receive their own clients' records.\n"
        "- **Audit log:** every client-profile view is recorded, including denied attempts.\n"
        "- **Minimum necessary:** the model uses only the fields it needs. No names, addresses or "
        "diagnoses go into it.\n"
        "- **Human in the loop:** risk scores suggest outreach. They never deny or change services.\n"
        "- **Synthetic data only:** this demo contains no real client information."
    )
    st.markdown("**Access log (this session)**")
    if st.session_state.access_log:
        st.dataframe(pd.DataFrame(st.session_state.access_log[::-1]), hide_index=True, width="stretch")
    else:
        st.caption("No client profiles viewed yet.")
