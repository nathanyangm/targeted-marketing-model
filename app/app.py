# Campaign targeting app for the targeted-marketing-model project.
# Loads the final model package (models/final_model_package/model.pkl), scores a customer list
# in the raw marketing_campaign.csv format, and returns who to contact with each customer's
# likelihood of responding. Run from the repo root:  streamlit run app/app.py

from pathlib import Path
import html
import io
import math
import pickle

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_PATH = ROOT / "models" / "final_model_package" / "model.pkl"
RAW_PATH = ROOT / "data" / "raw" / "marketing_campaign.csv"

TARGET = "Response"
RANDOM_STATE = 42
MIN_BATCH_FOR_RANKING = 50
PSI_MAJOR, DI_ALERT, PERFORMANCE_DROP_ALERT = 0.25, 0.80, 0.05

# Column groups, copied from the final notebook so new customers are prepared exactly like training data
SPEND = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
PURCHASE = ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
CAMPAIGN = ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]
LOG_COLS = ["Total_Spend", "NumDealsPurchases", "NumCatalogPurchases"] + SPEND
SCALE_COLS = ["Income", "Kidhome", "Teenhome", "Recency"] + SPEND + [
    "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases",
    "NumWebVisitsMonth", "Age", "Tenure_Days", "Total_Spend", "Total_Purchases", "Total_Prev_Accepted"]
PARTNERED_MAP = {"Married": 1, "Together": 1, "Single": 0, "Divorced": 0, "Widow": 0, "Alone": 0}
RAW_INPUT_COLUMNS = [
    "Year_Birth", "Education", "Marital_Status", "Income", "Kidhome", "Teenhome", "Dt_Customer", "Recency",
    *SPEND, "NumDealsPurchases", *PURCHASE, "NumWebVisitsMonth",
    "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5", "AcceptedCmp1", "AcceptedCmp2", "Complain"]

# Plain-English names for the predictors, used in the "top reasons" column
FRIENDLY = {
    "Income": "income", "Kidhome": "kids at home", "Teenhome": "teens at home",
    "Recency": "days since last purchase", "MntWines": "wine spend", "MntFruits": "fruit spend",
    "MntMeatProducts": "meat spend", "MntFishProducts": "fish spend", "MntSweetProducts": "sweets spend",
    "MntGoldProds": "gold spend", "NumDealsPurchases": "deal purchases", "NumWebPurchases": "web purchases",
    "NumCatalogPurchases": "catalog purchases", "NumStorePurchases": "store purchases",
    "NumWebVisitsMonth": "web visits", "Complain": "complained", "Is_Partnered": "has a partner",
    "Age": "age", "Tenure_Days": "customer tenure", "Total_Spend": "total spend",
    "Total_Purchases": "total purchases", "Total_Prev_Accepted": "past campaigns accepted",
    "Edu_Graduation": "graduate degree", "Edu_Master": "master's degree", "Edu_PhD": "PhD",
    "Lives_Alone": "lives alone", "Income_per_Person": "income per person"}
BINARY = {"Complain", "Is_Partnered", "Edu_Graduation", "Edu_Master", "Edu_PhD", "Lives_Alone"}


# ---------- Preparation (same functions as the final notebook) ----------

def clean(df):
    # Fix data errors and recode categories; nothing here is learned from data
    df = df.copy()
    df["Is_Partnered"] = df["Marital_Status"].map(PARTNERED_MAP)
    df["Education"] = df["Education"].replace({"2n Cycle": "Master"})
    df.loc[df["Year_Birth"] < 1920, "Year_Birth"] = np.nan
    df.loc[df["Income"] == 666666, "Income"] = np.nan
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], format="%d-%m-%Y")
    return df


def engineer(df, params):
    # Fill missing values with training values, build features and apply log transforms
    out = df.copy()
    out["Income"] = out["Income"].fillna(params["income_median"])
    out["Year_Birth"] = out["Year_Birth"].fillna(params["birth_median"])
    out["Is_Partnered"] = out["Is_Partnered"].fillna(params["partnered_mode"]).astype(int)
    out["Age"] = params["reference_date"].year - out["Year_Birth"]
    out["Tenure_Days"] = (params["reference_date"] - out["Dt_Customer"]).dt.days
    out["Total_Spend"] = out[SPEND].sum(axis=1)
    out["Total_Purchases"] = out[PURCHASE].sum(axis=1)
    out["Total_Prev_Accepted"] = out[CAMPAIGN].sum(axis=1)
    children = out["Kidhome"] + out["Teenhome"]
    out["Lives_Alone"] = ((out["Is_Partnered"] == 0) & (children == 0)).astype(int)
    out["Income_per_Person"] = out["Income"] / (1 + out["Is_Partnered"] + children)
    for level in ["Graduation", "Master", "PhD"]:
        out[f"Edu_{level}"] = (out["Education"] == level).astype(int)
    out[LOG_COLS] = np.log1p(out[LOG_COLS])
    return out


def model_input(pkg, customers_raw):
    # Raw rows -> the capped, standardized 27 predictors the model expects
    missing = [c for c in RAW_INPUT_COLUMNS if c not in customers_raw.columns]
    if missing:
        raise ValueError(f"The file is missing these columns: {', '.join(missing)}")
    params, caps = pkg["prep_params"], pkg["caps"]
    out = engineer(clean(customers_raw), params)
    out[SCALE_COLS] = params["scaler"].transform(out[SCALE_COLS])
    out[["Income_per_Person"]] = params["ipp_scaler"].transform(out[["Income_per_Person"]])
    X = out[pkg["features"]].copy()
    if X.isna().any().any():
        raise ValueError(f"Missing values remain in: {', '.join(X.columns[X.isna().any()])}")
    X[caps["cap_cols"]] = X[caps["cap_cols"]].clip(lower=caps["cap_low"], upper=caps["cap_high"], axis=1)
    return X


def top_reasons(pkg, X, n=2):
    # Each predictor's contribution to the log-odds (coefficient x value); the largest positive ones are the reasons
    contrib = X[pkg["features"]].to_numpy() * pkg["model"].coef_[0]
    reasons = []
    for row_c, row_x in zip(contrib, X[pkg["features"]].to_numpy()):
        idx = [i for i in np.argsort(-row_c)[:n] if row_c[i] > 0]
        parts = []
        for i in idx:
            name = pkg["features"][i]
            if name in BINARY:
                parts.append(FRIENDLY[name])
            else:
                parts.append(f"{'high' if row_x[i] > 0 else 'low'} {FRIENDLY[name]}")
        reasons.append(", ".join(parts) if parts else "no strong positive signal")
    return reasons


# ---------- Monitoring (same PSI and disparate impact checks as the final notebook) ----------

def batch_props(reference, values):
    values = np.asarray(values, dtype=float)
    if reference["kind"] == "binary":
        return np.array([(values == c).mean() for c in reference["categories"]])
    counts = np.bincount(np.searchsorted(reference["inner_edges"], values, side="right"),
                         minlength=len(reference["inner_edges"]) + 1)
    return counts / counts.sum()


def psi(expected, actual, eps=1e-4):
    expected, actual = np.clip(expected, eps, None), np.clip(actual, eps, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


# ---------- Loading ----------

@st.cache_resource
def load_package():
    with open(PACKAGE_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_demo_batch():
    # Rebuilds the held-out test set exactly as in the final notebook (same group-aware split and seed).
    # The model never saw these customers, and their actual responses are known, so the demo can prove results.
    raw = pd.read_csv(RAW_PATH, sep="\t")
    feature_columns = [c for c in raw.columns if c not in ("ID", TARGET)]
    group_key = raw[feature_columns].apply(lambda s: s.map(str)).agg("|".join, axis=1)
    groups = pd.factorize(group_key)[0]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    _, test_idx = next(splitter.split(raw, y=raw[TARGET], groups=groups))
    test_raw = raw.iloc[test_idx].reset_index(drop=True)
    return test_raw.drop_duplicates(subset=feature_columns + [TARGET]).reset_index(drop=True)


def read_upload(file):
    text = file.getvalue().decode("utf-8")
    sep = "\t" if text.split("\n", 1)[0].count("\t") > 0 else ","
    return pd.read_csv(io.StringIO(text), sep=sep)


# ---------- Page ----------

APP_NAME = "CampaignIQ"   # product name shown in the header; change it to whatever the team picks
TEAL, TEAL_DARK, GRAY = "#0F6E56", "#085041", "#9AA0A6"

st.set_page_config(page_title=APP_NAME, page_icon="🎯", layout="wide")
st.markdown("""
<style>
#MainMenu, footer, header [data-testid="stToolbar"] {visibility: hidden;}
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: #0F6E56; color: white; border-radius: 16px; padding: 28px 32px; margin-bottom: 24px;}
.hero h1 {color: white; font-size: 30px; margin: 0 0 6px 0; font-weight: 600;}
.hero p {color: #D7F0E6; font-size: 16px; margin: 0;}
.step {font-size: 13px; font-weight: 600; color: #0F6E56; letter-spacing: .04em; text-transform: uppercase; margin: 18px 0 6px;}
.kpi {background: white; border: 1px solid #E6E8EB; border-radius: 14px; padding: 18px 20px; height: 100%;}
.kpi .label {font-size: 13px; color: #5F6368; margin-bottom: 6px;}
.kpi .value {font-size: 30px; font-weight: 650; color: #1F2328; line-height: 1.1;}
.kpi .sub {font-size: 13px; color: #5F6368; margin-top: 6px;}
.kpi.good .value {color: #0F6E56;}
.kpi.bad .value {color: #B3261E;}
.health {background: white; border: 1px solid #E6E8EB; border-radius: 14px; padding: 16px 18px;}
.health .title {font-size: 14px; font-weight: 600; color: #1F2328; margin-bottom: 4px;}
.health .detail {font-size: 13px; color: #5F6368;}
.dot {display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px;}
.ok {background: #1D9E75;} .warn {background: #EF9F27;} .alert {background: #E24B4A;} .wait {background: #9AA0A6;}
.note {font-size: 13px; color: #5F6368;}
.compare {background: white; border: 1px solid #E6E8EB; border-radius: 14px; padding: 18px 20px;}
.compare table {width: 100%; border-collapse: collapse; font-size: 14px;}
.compare td, .compare th {padding: 8px 4px; border-bottom: 1px solid #F0F1F3; text-align: right;}
.compare th {color: #5F6368; font-weight: 500;}
.compare td:first-child, .compare th:first-child {text-align: left;}
.compare tr.ours td {font-weight: 650; color: #0F6E56;}
</style>
""", unsafe_allow_html=True)


def kpi(label, value, sub="", tone=""):
    return (f'<div class="kpi {tone}"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="sub">{sub}</div></div>')


def health(status, title, detail):
    return (f'<div class="health"><div class="title"><span class="dot {status}"></span>{title}</div>'
            f'<div class="detail">{detail}</div></div>')


pkg = load_package()

st.markdown(f"""
<div class="hero">
  <h1>{APP_NAME}</h1>
  <p>Upload your customer list. Get back exactly who to contact in your next campaign,
  ranked by how likely each customer is to respond.</p>
</div>""", unsafe_allow_html=True)

# Sidebar: campaign settings and the demo drift switch
with st.sidebar:
    st.markdown("### Campaign settings")
    share = st.slider("Contact the top % of customers", 5, 100, int(pkg["top_share"] * 100), step=5,
                      help="The model ranks customers. How far down the list to go is a business choice. "
                           "40% is the project's chosen cutoff.") / 100
    cost = st.number_input("Cost per contact", min_value=0.0, value=3.0, step=0.5)
    revenue = st.number_input("Revenue per response", min_value=0.0, value=11.0, step=0.5)
    st.divider()
    st.markdown("### Demo")
    simulate_drift = st.toggle("Simulate data drift",
                               help="Raises income by 60% and adds 30 days since last purchase, "
                                    "as if the customer base had changed.")
    st.divider()
    st.caption("Model: logistic regression, 27 predictors, reweighed for fairness on partner status. "
               f"Test PR-AUC {pkg['baseline_metrics']['PR-AUC']:.3f}.")

# Step 1: customer list
st.markdown('<div class="step">Step 1 · Your customer list</div>', unsafe_allow_html=True)
uploaded = st.file_uploader("Customer file in the marketing_campaign.csv format (tab or comma separated)",
                            type=["csv", "tsv", "txt"])
template = pd.DataFrame(columns=["ID"] + RAW_INPUT_COLUMNS).to_csv(index=False).encode()
st.download_button("Download blank template", template, "customer_template.csv", "text/csv")

if uploaded is not None:
    customers = read_upload(uploaded)
    source = uploaded.name
else:
    st.info("Upload a customer file to get started.")
    st.stop()

if simulate_drift:
    customers = customers.copy()
    customers["Income"] = customers["Income"] * 1.6
    customers["Recency"] = customers["Recency"] + 30

try:
    X = model_input(pkg, customers)
except (ValueError, KeyError) as err:
    st.error(f"This file can't be scored: {err}")
    st.stop()

proba = pkg["model"].predict_proba(X[pkg["features"]])[:, 1]
has_response = TARGET in customers.columns and customers[TARGET].notna().all()
n = len(customers)
st.success(f"Scored {n:,} customers from {html.escape(source)}. All required columns found.")

order = np.argsort(-proba)
rank = np.empty(n, dtype=int)
rank[order] = np.arange(1, n + 1)
if n >= MIN_BATCH_FOR_RANKING:
    contact = rank <= math.ceil(share * n)
else:
    contact = proba >= pkg["contact_threshold"]
    st.warning(f"Fewer than {MIN_BATCH_FOR_RANKING} customers, so the saved probability cutoff is used "
               "instead of the slider.")

if has_response:
    y = customers[TARGET].to_numpy().astype(int)
    responders, responders_all = y[contact].sum(), y.sum()
    resp_label = "Responders reached"
else:
    responders, responders_all = proba[contact].sum(), proba.sum()
    resp_label = "Expected responders"
n_contact = int(contact.sum())
profit = revenue * responders - cost * n_contact
profit_all = revenue * responders_all - cost * n
random_resp = responders_all / n * n_contact
profit_random = revenue * random_resp - cost * n_contact

# Step 2: results
st.markdown('<div class="step">Step 2 · Campaign results</div>', unsafe_allow_html=True)
k1, k2, k3, k4 = st.columns(4)
k1.markdown(kpi("Customers to contact", f"{n_contact:,}", f"{n_contact / n:.0%} of {n:,} customers"),
            unsafe_allow_html=True)
k2.markdown(kpi(resp_label, f"{responders:,.0f}",
                f"{responders / max(responders_all, 1e-9):.0%} of all responders"), unsafe_allow_html=True)
k3.markdown(kpi("Response rate", f"{responders / max(n_contact, 1):.0%}",
                f"vs {responders_all / n:.0%} if you contact everyone"), unsafe_allow_html=True)
k4.markdown(kpi("Campaign profit", f"{profit:+,.0f}", f"contact everyone: {profit_all:+,.0f}",
                "good" if profit >= 0 else "bad"), unsafe_allow_html=True)
st.markdown(f'<div class="note" style="margin-top:8px">'
            + ("Actual results: this file includes real responses."
               if has_response else
               "Estimated from the model's probabilities: this file has no actual responses.")
            + "</div>", unsafe_allow_html=True)

st.write("")
chart_col, compare_col = st.columns([3, 2], gap="large")
with chart_col:
    steps = np.arange(1, n + 1)
    gained = np.cumsum(y[order]) if has_response else np.cumsum(proba[order])
    curve = pd.DataFrame({"share": steps / n * 100, "profit": revenue * gained - cost * steps})
    best = curve.loc[curve["profit"].idxmax()]
    base = alt.Chart(curve).encode(
        x=alt.X("share:Q", title="Share of customers contacted (%)", scale=alt.Scale(domain=[0, 100])),
        y=alt.Y("profit:Q", title="Profit"))
    area = base.mark_area(color=TEAL, opacity=0.12)
    line = base.mark_line(color=TEAL, strokeWidth=2.5)
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=GRAY).encode(y="y:Q")
    cut = alt.Chart(pd.DataFrame({"x": [share * 100]})).mark_rule(
        color=TEAL_DARK, strokeDash=[5, 4], strokeWidth=2).encode(x="x:Q")
    peak = alt.Chart(pd.DataFrame([best])).mark_point(color="#EF9F27", size=90, filled=True).encode(
        x="share:Q", y="profit:Q", tooltip=[alt.Tooltip("share:Q", format=".0f", title="% contacted"),
                                             alt.Tooltip("profit:Q", format="+,.0f", title="Peak profit")])
    st.markdown("**Profit as you contact more customers**")
    st.altair_chart((area + line + zero + cut + peak).properties(height=280).configure_view(strokeWidth=0)
                    .configure_axis(grid=True, gridColor="#F0F1F3", labelColor="#5F6368", titleColor="#5F6368"),
                    use_container_width=True)
    st.markdown(f'<div class="note">Dashed line: your cutoff. Orange point: profit peaks at '
                f'{best["profit"]:+,.0f} with {best["share"]:.0f}% contacted at these costs.</div>',
                unsafe_allow_html=True)
with compare_col:
    st.markdown("**How the strategies compare**")
    st.markdown(f"""
<div class="compare"><table>
<tr><th>Strategy</th><th>Contacted</th><th>Responders</th><th>Profit</th></tr>
<tr><td>Contact everyone</td><td>{n:,}</td><td>{responders_all:,.0f}</td><td>{profit_all:+,.0f}</td></tr>
<tr><td>Random {share:.0%}</td><td>{n_contact:,}</td><td>{random_resp:,.0f}</td><td>{profit_random:+,.0f}</td></tr>
<tr class="ours"><td>{APP_NAME} top {share:.0%}</td><td>{n_contact:,}</td><td>{responders:,.0f}</td><td>{profit:+,.0f}</td></tr>
</table>
<div class="note" style="margin-top:10px">Same budget as random targeting,
{responders / max(random_resp, 1e-9):.1f}× the responders.</div></div>""", unsafe_allow_html=True)

# Step 3: contact list and health check
st.markdown('<div class="step">Step 3 · Act on it</div>', unsafe_allow_html=True)
tab_list, tab_health = st.tabs(["Contact list", "Batch health check"])

with tab_list:
    table = pd.DataFrame({
        "Rank": rank,
        "Customer ID": customers["ID"].astype(str) if "ID" in customers.columns else (np.arange(n) + 1).astype(str),
        "Likelihood": proba,
        "Decision": np.where(contact, "Contact", "Skip"),
        "Why": top_reasons(pkg, X),
    }).sort_values("Rank")
    show_all = st.toggle("Show customers to skip too", value=False)
    view = table if show_all else table[table["Decision"] == "Contact"]
    styled = view.style.map(
        lambda v: ("background-color:#E1F5EE;color:#085041;font-weight:600" if v == "Contact"
                   else "background-color:#F1F3F4;color:#5F6368"), subset=["Decision"])
    st.dataframe(styled, hide_index=True, use_container_width=True, height=380,
                 column_config={
                     "Rank": st.column_config.NumberColumn(width="small"),
                     "Likelihood": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=1),
                     "Why": st.column_config.TextColumn("Top reasons", width="large")})
    dl_col, note_col = st.columns([1, 3])
    contact_list = table[table["Decision"] == "Contact"].assign(Likelihood=lambda d: d["Likelihood"].round(3))
    dl_col.download_button("Download contact list", contact_list.to_csv(index=False).encode(),
                           "contact_list.csv", "text/csv", type="primary", use_container_width=True)
    note_col.markdown('<div class="note">Likelihood is for ranking. The model was trained with reweighing '
                      "for fairness, so it isn't an exact response rate for each person.</div>",
                      unsafe_allow_html=True)

with tab_health:
    psi_table = pd.Series({c: psi(pkg["feature_reference"][c]["props"],
                                  batch_props(pkg["feature_reference"][c], X[c]))
                           for c in pkg["features"]}).sort_values(ascending=False)
    score_psi = psi(pkg["score_reference"]["props"], batch_props(pkg["score_reference"], proba))
    rates = pd.Series(contact).groupby(X["Is_Partnered"].to_numpy()).mean()
    di = rates.min() / rates.max() if len(rates) > 1 and rates.max() > 0 else 1.0
    drifted = psi_table[psi_table > PSI_MAJOR]

    h1, h2, h3, h4 = st.columns(4)
    if drifted.empty:
        h1.markdown(health("ok", "Data drift: stable",
                           f"Largest shift: {FRIENDLY[psi_table.index[0]]} (PSI {psi_table.iloc[0]:.2f})"),
                    unsafe_allow_html=True)
    else:
        h1.markdown(health("alert", f"Data drift: {len(drifted)} alerts",
                           "Shifted: " + ", ".join(FRIENDLY[c] for c in drifted.index[:3])),
                    unsafe_allow_html=True)
    h2.markdown(health("ok" if score_psi <= PSI_MAJOR else "alert",
                       "Score drift: " + ("stable" if score_psi <= PSI_MAJOR else "alert"),
                       f"Score PSI {score_psi:.2f} (alert above {PSI_MAJOR})"), unsafe_allow_html=True)
    h3.markdown(health("ok" if di >= DI_ALERT else "warn",
                       "Fairness: " + ("passes" if di >= DI_ALERT else "check"),
                       f"Partner status disparate impact {di:.2f} (four-fifths rule: 0.80)"),
                unsafe_allow_html=True)
    if has_response:
        pr = average_precision_score(y, proba)
        drop = pkg["baseline_metrics"]["PR-AUC"] - pr
        h4.markdown(health("ok" if drop <= PERFORMANCE_DROP_ALERT else "alert",
                           "Performance: " + ("on track" if drop <= PERFORMANCE_DROP_ALERT else "dropped"),
                           f"PR-AUC {pr:.3f} vs baseline {pkg['baseline_metrics']['PR-AUC']:.3f}"),
                    unsafe_allow_html=True)
    else:
        h4.markdown(health("wait", "Performance: waiting",
                           "Checked once campaign responses arrive"), unsafe_allow_html=True)

    st.write("")
    psi_chart = pd.DataFrame({"Predictor": [FRIENDLY[c] for c in psi_table.index[:10]],
                              "PSI": psi_table.values[:10]})
    bars = alt.Chart(psi_chart).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("PSI:Q", title="Population Stability Index (higher = more change vs training data)"),
        y=alt.Y("Predictor:N", sort="-x", title=None),
        color=alt.condition(alt.datum.PSI > PSI_MAJOR, alt.value("#E24B4A"), alt.value(TEAL)))
    limit = alt.Chart(pd.DataFrame({"x": [PSI_MAJOR]})).mark_rule(color="#E24B4A", strokeDash=[4, 4]).encode(x="x:Q")
    st.markdown("**Most-shifted predictors in this batch**")
    st.altair_chart((bars + limit).properties(height=300).configure_view(strokeWidth=0), use_container_width=True)