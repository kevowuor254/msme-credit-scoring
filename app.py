import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="MSME Credit Scoring Dashboard", page_icon="📊", layout="wide")

# Colours
NAVY, BLUE, PINK, GREY, LIGHT = "#072D59", "#1F5FA8", "#E8506E", "#9AA6B2", "#DBF2FC"
BAND_COL = {"Approve": "#2E8B57", "Review": "#D99A1E", "Decline": "#C0392B"}
APPROVE, REVIEW = 630, 580

# Data
D = "data/"
sc = json.load(open(D + "scorecard.json"))
kenya = json.load(open(D + "kenya_es2025.json"))
tradeoff = pd.read_csv(D + "tradeoff.csv")
dist = pd.read_csv(D + "score_dist.csv")
cal = pd.read_csv(D + "calibration.csv")
roc = pd.read_csv(D + "roc.csv")
port = pd.read_csv(D + "portfolio.csv")
by_year = pd.read_csv(D + "by_year.csv")
cube = pd.read_csv(D + "cube.csv.gz")
mix = pd.read_csv(D + "score_mix.csv")
M = sc["metrics"]


def layout(fig, h=360, **kw):
    kw.setdefault("legend", dict(orientation="h", y=1.12, x=0))
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color=NAVY), **kw)
    fig.update_xaxes(showgrid=False, linecolor="#C9D3DD")
    fig.update_yaxes(gridcolor="#EEF2F6", zeroline=False)
    return fig


def band_of(s):
    return "Approve" if s >= APPROVE else "Review" if s >= REVIEW else "Decline"


def to_band(value, edges, labels):
    for e, l in zip(edges[1:], labels):
        if value <= e:
            return l
    return labels[-1]


st.markdown(f"""<style>
  .stApp {{background:#F2F5F9;}}
  header[data-testid="stHeader"] {{background:transparent;}}
  .block-container {{padding-top:1rem; max-width:1300px;}}
  h1, h2, h3 {{color:{NAVY};}}
  /* Report banner */
  .banner {{background:linear-gradient(90deg,{NAVY} 0%,#0E4A8A 100%);border-radius:14px;padding:22px 28px;color:white;margin-bottom:14px;
           display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:10px}}
  .banner h1 {{color:white;font-size:1.9rem;margin:0;padding:0;line-height:1.15}}
  .banner p {{margin:4px 0 0;color:#CFE3F2;font-size:.92rem}}
  .banner .tag {{background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.25);border-radius:999px;padding:5px 12px;font-size:.78rem;color:#E6F1FA}}
  /* Pages as pills */
  div[role="tablist"] {{gap:8px;flex-wrap:wrap;border-bottom:none !important;box-shadow:none !important}}
  div[data-testid="stTab"] {{background:white;border:1px solid #DCE4EC;border-radius:999px;padding:6px 16px !important;margin:0 !important}}
  div[data-testid="stTab"][aria-selected="true"] {{background:{PINK};border-color:{PINK}}}
  div[data-testid="stTab"][aria-selected="true"] p {{color:white !important;font-weight:600}}
  div[data-testid="stTab"]::after, div[role="tablist"]::after {{display:none !important}}
  /* Cards */
  div[class*="st-key-card"] {{background:white;border:1px solid #E3E9EF !important;border-radius:14px;
     box-shadow:0 2px 10px rgba(7,45,89,.06);padding:18px 20px}}
  .card-title {{font-weight:700;color:{NAVY};font-size:1.02rem;margin:0}}
  .card-sub {{color:#5B6F86;font-size:.84rem;margin:2px 0 8px}}
  /* KPI cards */
  .kpi {{background:white;border:1px solid #E3E9EF;border-left:5px solid var(--c);border-radius:12px;padding:14px 16px;
        box-shadow:0 2px 10px rgba(7,45,89,.06);height:100%}}
  .kpi .l {{font-size:.78rem;color:#5B6F86;text-transform:uppercase;letter-spacing:.05em;font-weight:600}}
  .kpi .v {{font-size:1.9rem;font-weight:700;color:{NAVY};line-height:1.2;margin-top:4px}}
  .kpi .s {{font-size:.8rem;color:#5B6F86;margin-top:2px}}
  .pill {{display:inline-block;padding:4px 14px;border-radius:999px;color:white;font-weight:700;font-size:1.25rem;margin-top:6px}}
</style>""", unsafe_allow_html=True)


def kpi(label, value, sub="", color=BLUE):
    return f"<div class='kpi' style='--c:{color}'><div class='l'>{label}</div><div class='v'>{value}</div><div class='s'>{sub}</div></div>"


def card_head(title, sub=""):
    st.markdown(f"<p class='card-title'>{title}</p><p class='card-sub'>{sub}</p>", unsafe_allow_html=True)


st.markdown("""<div class='banner'><div><h1>MSME Credit Scoring Dashboard</h1>
<p>Explainable credit scorecard for small-business lending · Kevin Omondi Owuor · <a href='https://kevowuor254.github.io' style='color:#FFB3C1'>Portfolio</a></p></div>
<span class='tag'>Data: SBA loans 1987–2010 · World Bank Enterprise Survey 2025</span></div>""", unsafe_allow_html=True)

tabs = st.tabs(["Score an applicant", "Portfolio insights", "Model check", "Kenya context", "About"])

# Tab 1: Score an applicant
with tabs[0]:
    P = sc["points"]
    kpi_row = st.container()
    left, right = st.columns([1, 1.45], gap="medium")
    with left:
        with st.container(key="card1"):
            card_head("Applicant details", "Change any field and the score updates instantly")
            sectors = sorted(k for k in P["sector"] if k != "Not recorded")
            sector = st.selectbox("Sector", sectors, index=sectors.index("Manufacturing"))
            c1, c2 = st.columns(2)
            business = c1.radio("Business age", ["Existing", "New"], horizontal=True)
            location = c2.radio("Location", ["Urban", "Rural"], horizontal=True)
            employees = c1.number_input("Employees", 0, 500, 12)
            amount = c2.number_input("Loan amount (USD)", 1000, 5_000_000, 150_000, step=5000)
            term = c1.number_input("Loan term (months)", 1, 360, 120)
            guarantee = c2.slider("Guarantee share (%)", 0, 100, 75)
            c3, c4, c5 = st.columns(3)
            revolving = c3.radio("Revolving line", ["No", "Yes"], horizontal=True)
            lowdoc = c4.radio("Low-doc loan", ["No", "Yes"], horizontal=True)
            franchise = c5.radio("Franchise", ["No", "Yes"], horizontal=True)

    app = {
        "sector": sector, "business": business, "location": location, "revolving": revolving, "lowdoc": lowdoc,
        "franchise": franchise, "real_estate": "Yes" if term >= 240 else "No",
        "term_band": to_band(term, [-1, 12, 36, 60, 84, 119, 239, 1e9], ["≤1 yr", "1–3 yrs", "3–5 yrs", "5–7 yrs", "7–10 yrs", "10–20 yrs", "20+ yrs"]),
        "emp_band": to_band(employees, [-1, 1, 3, 5, 10, 20, 50, 1e9], ["0–1", "2–3", "4–5", "6–10", "11–20", "21–50", "50+"]),
        "amt_band": to_band(amount, [0, 25e3, 50e3, 100e3, 250e3, 500e3, 1e6, 1e12], ["≤25k", "25–50k", "50–100k", "100–250k", "250–500k", "500k–1M", "1M+"]),
        "guar_band": to_band(guarantee / 100, [-0.01, 0.5, 0.6, 0.75, 0.85, 1.0], ["≤50%", "50–60%", "60–75%", "75–85%", "85–100%"]),
    }
    typical = sc["base"] + sum(np.mean(list(P[f].values())) for f in sc["features"])
    contrib = {f: P[f].get(app[f], 0) - np.mean(list(P[f].values())) for f in sc["features"]}
    score = sc["base"] + sum(P[f].get(app[f], 0) for f in sc["features"])
    pd_est = 1 / (1 + np.exp((score - sc["offset"]) / sc["factor"]))
    band = band_of(score)
    pct = (dist.paid + dist.defaulted)[dist.score < score].sum() / (dist.paid + dist.defaulted).sum()

    with kpi_row:
        k = st.columns(4)
        k[0].markdown(kpi("Credit score", f"{score:.0f}", "Scale 300–850", NAVY), unsafe_allow_html=True)
        k[1].markdown(kpi("Decision", f"<span class='pill' style='background:{BAND_COL[band]}'>{band}</span>",
                          f"Approve {APPROVE}+ · Review {REVIEW}–{APPROVE - 1}", BAND_COL[band]), unsafe_allow_html=True)
        k[2].markdown(kpi("Default probability", f"{pd_est:.1%}", "Normal lending conditions", PINK), unsafe_allow_html=True)
        k[3].markdown(kpi("Ranks above", f"{pct:.0%}", "of 2005–2010 applicants", BLUE), unsafe_allow_html=True)
        st.write("")

    with right:
        with st.container(key="card2"):
            card_head("Score position", "Where this applicant sits against the decision bands")
            g = go.Figure(go.Indicator(
                mode="gauge+number", value=round(score), number=dict(font=dict(color=NAVY, size=40)),
                gauge=dict(axis=dict(range=[300, 850], tickcolor="#9AA6B2"), bar=dict(color=NAVY, thickness=0.28), borderwidth=0,
                           steps=[dict(range=[300, REVIEW], color="#F6D5D2"), dict(range=[REVIEW, APPROVE], color="#FBEBC8"),
                                  dict(range=[APPROVE, 850], color="#D3EEDD")],
                           threshold=dict(line=dict(color=PINK, width=3), value=APPROVE))))
            st.plotly_chart(layout(g, 240).update_layout(margin=dict(l=40, r=40, t=25, b=10)), width="stretch")
        with st.container(key="card3"):
            card_head("How the score was built", f"From a typical applicant ({typical:.0f}) to this applicant ({score:.0f}), factor by factor")
            items = sorted(((sc["labels"][f], v) for f, v in contrib.items() if abs(v) >= 1), key=lambda t: -abs(t[1]))
            fig = go.Figure(go.Waterfall(
                orientation="v", measure=["absolute"] + ["relative"] * len(items) + ["total"],
                x=["Typical"] + [n.replace(" (USD)", "").replace("Government ", "") for n, _ in items] + ["This applicant"],
                y=[typical] + [v for _, v in items] + [0], base=0,
                text=[f"{typical:.0f}"] + [f"{v:+.0f}" for _, v in items] + [f"{score:.0f}"], textposition="outside",
                increasing=dict(marker=dict(color=BLUE)), decreasing=dict(marker=dict(color=PINK)),
                totals=dict(marker=dict(color=NAVY)), connector=dict(line=dict(color="#C9D3DD", width=1)),
                hovertemplate="%{x}: %{text}<extra></extra>"))
            lo = min(typical, score) - max(abs(v) for _, v in items) * 1.6 if items else typical - 50
            fig.update_yaxes(range=[lo, max(typical, score) + max([abs(v) for _, v in items] or [10]) * 1.5], title="Points")
            fig.update_xaxes(tickangle=-35)
            st.plotly_chart(layout(fig, 360, showlegend=False), width="stretch")

# Tab 2: Portfolio insights
ORDER = {"term_band": ["≤1 yr", "1–3 yrs", "3–5 yrs", "5–7 yrs", "7–10 yrs", "10–20 yrs", "20+ yrs"],
         "amt_band": ["≤25k", "25–50k", "50–100k", "100–250k", "250–500k", "500k–1M", "1M+"]}
with tabs[1]:
    fcol, main = st.columns([1, 3.3], gap="medium")
    with fcol:
        with st.container(key="card_f"):
            card_head("Filters", "All visuals on this page update together")
            yrs = st.slider("Approval years", 1989, 2010, (1989, 2010))
            sec_opts = sorted(x for x in cube.sector.unique() if x != "Not recorded")
            secs = st.multiselect("Sector", sec_opts, placeholder="All sectors")
            ages = st.multiselect("Business age", ["Existing", "New"], placeholder="All")
            locs = st.multiselect("Location", ["Urban", "Rural"], placeholder="All")
    f = cube[cube.year.between(*yrs)]
    if secs: f = f[f.sector.isin(secs)]
    if ages: f = f[f.business.isin(ages)]
    if locs: f = f[f.location.isin(locs)]
    base_rate = cube.defaults.sum() / cube.loans.sum()
    with main:
        if f.loans.sum() == 0:
            st.info("No loans match these filters.")
        else:
            rate = f.defaults.sum() / f.loans.sum()
            k = st.columns(4)
            k[0].markdown(kpi("Loans", f"{f.loans.sum():,}", f"{f.loans.sum() / cube.loans.sum():.0%} of all loans", NAVY), unsafe_allow_html=True)
            arrow = "▲" if rate > base_rate else "▼"
            k[1].markdown(kpi("Default rate", f"{rate:.1%}", f"{arrow} {abs(rate - base_rate) * 100:.1f} pts vs all loans ({base_rate:.1%})", PINK), unsafe_allow_html=True)
            k[2].markdown(kpi("Total lent", f"${f.amount.sum() / 1e9:,.1f}bn", "Gross approved amount", BLUE), unsafe_allow_html=True)
            k[3].markdown(kpi("Average loan", f"${f.amount.sum() / f.loans.sum() / 1e3:,.0f}k", "Per approved loan", "#2E8B57"), unsafe_allow_html=True)
            st.write("")
            c1, c2 = st.columns([1.15, 1], gap="medium")
            with c1:
                with st.container(key="card_trend"):
                    card_head("Default rate by approval year", "Loans approved just before 2008 defaulted far more often")
                    y = f.groupby("year")[["loans", "defaults"]].sum().reset_index()
                    y["rate"] = y.defaults / y.loans
                    fig = go.Figure(go.Scatter(x=y.year, y=y.rate, mode="lines+markers", line=dict(color=PINK, width=2), fill="tozeroy",
                                               fillcolor="rgba(232,80,110,.08)", marker=dict(size=7),
                                               customdata=y.loans, hovertemplate="%{x}: %{y:.1%} defaulted<br>%{customdata:,} loans<extra></extra>"))
                    if yrs[0] <= 2008 and yrs[1] >= 2006:
                        fig.add_vrect(x0=2005.5, x1=2008.5, fillcolor=LIGHT, opacity=0.7, line_width=0, layer="below",
                                      annotation_text="Pre-crisis loans", annotation_position="top left")
                    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
                    st.plotly_chart(layout(fig, 330, showlegend=False), width="stretch")
            with c2:
                with st.container(key="card_break"):
                    card_head("Default rate by segment", "Choose how to slice the filtered loans")
                    dims = {"Sector": "sector", "Loan term": "term_band", "Loan amount (USD)": "amt_band", "Business age": "business", "Location": "location"}
                    dname = st.selectbox("Slice by", list(dims), label_visibility="collapsed")
                    dc = dims[dname]
                    g = f[f[dc] != "Not recorded"].groupby(dc)[["loans", "defaults"]].sum().reset_index()
                    g["rate"] = g.defaults / g.loans
                    g = g.set_index(dc).reindex(ORDER[dc]).dropna().reset_index() if dc in ORDER else g.sort_values("rate")
                    fig = go.Figure(go.Bar(x=g.rate, y=g[dc], orientation="h", marker=dict(color=BLUE, cornerradius=4),
                                           text=[f"{v:.0%}" for v in g.rate], textposition="outside", customdata=g.loans,
                                           hovertemplate="%{y}<br>%{x:.1%} defaulted<br>%{customdata:,} loans<extra></extra>"))
                    fig.update_xaxes(tickformat=".0%", range=[0, g.rate.max() * 1.25])
                    st.plotly_chart(layout(fig, max(260, 40 + 24 * len(g)), showlegend=False), width="stretch")
            with st.container(key="card_heat"):
                card_head("Risk heatmap: sector × loan term", "Darker cells default more often; hover for loan counts")
                h = f[(f.sector != "Not recorded")].groupby(["sector", "term_band"])[["loans", "defaults"]].sum().reset_index()
                h = h[h.loans >= 30]
                h["rate"] = h.defaults / h.loans
                piv = h.pivot(index="sector", columns="term_band", values="rate").reindex(columns=ORDER["term_band"])
                cnt = h.pivot(index="sector", columns="term_band", values="loans").reindex(columns=ORDER["term_band"])
                piv = piv.loc[piv.mean(axis=1).sort_values().index]
                cnt = cnt.loc[piv.index]
                fig = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index, customdata=cnt.values,
                                           colorscale=[[0, "#F1F6FB"], [0.5, "#6E9BCB"], [1, NAVY]], xgap=2, ygap=2,
                                           text=[[f"{v:.0%}" if v == v else "" for v in row] for row in piv.values], texttemplate="%{text}",
                                           hovertemplate="%{y} · %{x}<br>%{z:.1%} defaulted<br>%{customdata:,} loans<extra></extra>",
                                           colorbar=dict(tickformat=".0%", thickness=10, outlinewidth=0)))
                st.plotly_chart(layout(fig, 40 + 28 * len(piv)), width="stretch")
                st.caption("Cells with fewer than 30 loans are left blank.")

# Tab 3: Model check
with tabs[2]:
    k = st.columns(4)
    k[0].markdown(kpi("AUC · scorecard", f"{M['auc_scorecard']:.2f}", "0.5 = guessing · 1.0 = perfect", NAVY), unsafe_allow_html=True)
    k[1].markdown(kpi("AUC · black-box benchmark", f"{M['auc_boosting']:.2f}", "Gradient boosting", GREY), unsafe_allow_html=True)
    k[2].markdown(kpi("KS · scorecard", f"{M['ks_scorecard']:.2f}", "Max separation of good vs bad", BLUE), unsafe_allow_html=True)
    k[3].markdown(kpi("Benchmark power kept", f"{(M['auc_scorecard'] - .5) / (M['auc_boosting'] - .5):.0%}", "…while staying fully explainable", PINK), unsafe_allow_html=True)
    st.write("")
    st.caption(f"Trained on {M['n_train']:,} loans approved {M['train_years']}; tested on {M['n_test']:,} later loans ({M['test_years']}) it never saw.")

    with st.container(key="card_cut"):
        card_head("Set the decision cut-offs", "Move the sliders to see who gets approved and how many of them default")
        s1, s2, s3 = st.columns([1.2, 1.2, 1])
        appr = s1.slider("Approve at or above", 500, 750, APPROVE, 10)
        rev = s2.slider("Review at or above", 450, appr, min(REVIEW, appr), 10)
        period = s3.radio("Applicants from", ["2005–2010", "1987–2004"], horizontal=True, help="2005–2010 includes the 2008 crisis")
        m = mix[mix.period == period].copy()
        m["band"] = np.select([m.score_bin >= appr, m.score_bin >= rev], ["Approve", "Review"], "Decline")
        b = m.groupby("band")[["loans", "defaults"]].sum().reindex(["Approve", "Review", "Decline"]).fillna(0)
        b["share"] = b.loans / b.loans.sum()
        b["rate"] = (b.defaults / b.loans.replace(0, np.nan)).fillna(0)
        d1, d2 = st.columns([1, 1.3])
        with d1:
            fig = go.Figure(go.Pie(labels=b.index, values=b.loans, hole=.62, sort=False,
                                   marker=dict(colors=[BAND_COL[x] for x in b.index], line=dict(color="white", width=2)),
                                   textinfo="percent", customdata=b.rate,
                                   hovertemplate="%{label}: %{percent} of applicants<br>%{customdata:.1%} defaulted<extra></extra>"))
            fig.add_annotation(text=f"<b>{b.loc['Approve', 'share']:.0%}</b><br>approved", showarrow=False, font=dict(size=16, color=NAVY))
            st.plotly_chart(layout(fig, 280, legend=dict(orientation="h", y=-0.05)), width="stretch")
        with d2:
            tbl = pd.DataFrame({"Decision": b.index, "Share of applicants": [f"{v:.0%}" for v in b.share],
                                "Default rate": [f"{v:.1%}" for v in b.rate]})
            st.dataframe(tbl, hide_index=True, width="stretch")
            fig = go.Figure(go.Scatter(x=tradeoff.approval_rate, y=tradeoff.bad_rate_approved, mode="lines", line=dict(color=BLUE, width=2),
                                       customdata=tradeoff.cutoff, hovertemplate="Cut-off %{customdata}<br>Approve %{x:.0%}<br>Default %{y:.1%}<extra></extra>"))
            row = tradeoff.loc[(tradeoff.cutoff - appr).abs().idxmin()]
            fig.add_trace(go.Scatter(x=[row.approval_rate], y=[row.bad_rate_approved], mode="markers",
                                     marker=dict(color=PINK, size=12, line=dict(color="white", width=2)), hoverinfo="skip"))
            fig.update_xaxes(title="Share approved (2005–2010)", tickformat=".0%")
            fig.update_yaxes(title="Default among approved", tickformat=".0%")
            st.plotly_chart(layout(fig, 200, showlegend=False), width="stretch")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(key="card_dist"):
            card_head("Score distribution", "Repaid loans score higher than defaulted ones")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=dist.score, y=dist.paid / dist.paid.sum(), name="Paid in full", marker_color=BLUE, opacity=.85))
            fig.add_trace(go.Bar(x=dist.score, y=dist.defaulted / dist.defaulted.sum(), name="Defaulted", marker_color=PINK, opacity=.75))
            fig.update_layout(barmode="overlay", bargap=0.05)
            fig.update_yaxes(tickformat=".0%")
            fig.update_xaxes(title="Score")
            st.plotly_chart(layout(fig, 300), width="stretch")
    with c2:
        with st.container(key="card_roc"):
            card_head("ROC curve", "Closer to the top-left is better")
            fig = go.Figure()
            for name, col in [("Scorecard", BLUE), ("Boosting", PINK)]:
                r = roc[roc.model == name]
                fig.add_trace(go.Scatter(x=r.fpr, y=r.tpr, name=name, line=dict(color=col, width=2)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Guessing", line=dict(color=GREY, dash="dot", width=1)))
            fig.update_xaxes(title="False positive rate")
            fig.update_yaxes(title="True positive rate")
            st.plotly_chart(layout(fig, 300), width="stretch")
    with st.container(key="card_cal"):
        card_head("Stress test: predicted vs actual defaults", "The ranking held through the 2008 crisis, but every decile defaulted more than predicted")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=cal.decile + 1, y=cal.predicted, name="Predicted (normal conditions)", marker_color=BLUE))
        fig.add_trace(go.Bar(x=cal.decile + 1, y=cal.actual, name="Actual (2005–2010)", marker_color=PINK))
        fig.update_xaxes(title="Score decile (1 = riskiest)", dtick=1)
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(layout(fig, 300, bargap=0.25), width="stretch")
        st.caption("Lesson for a lender: stress-test cut-offs and recalibrate after an economic shock.")

# Tab 4: Kenya context
with tabs[3]:
    comp, bs = kenya["compare"], kenya["by_size"]
    k = st.columns(4)
    k[0].markdown(kpi("Small firms with a bank loan", f"{bs['Firms with a bank loan (%)'][0]:.0f}%", f"vs {bs['Firms with a bank loan (%)'][2]:.0f}% of large firms", PINK), unsafe_allow_html=True)
    k[1].markdown(kpi("Investment self-funded", f"{comp['Investment financed internally (%)'][0]:.0f}%", "Share of investment from own funds", NAVY), unsafe_allow_html=True)
    k[2].markdown(kpi("Firms with a bank account", f"{comp['Firms with a checking or savings account (%)'][0]:.0f}%", "Banked, but not borrowing", BLUE), unsafe_allow_html=True)
    k[3].markdown(kpi("Finance is top obstacle", f"{comp['Firms naming access to finance as biggest obstacle (%)'][0]:.1f}%",
                      f"vs {comp['Firms naming access to finance as biggest obstacle (%)'][1]:.0f}% in Sub-Saharan Africa", "#2E8B57"), unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns([1.5, 1], gap="medium")
    with c1:
        with st.container(key="card_kcomp"):
            card_head("Kenya vs peers", "World Bank Enterprise Survey 2025")
            fig = go.Figure()
            short = ["Has bank account", "Uses banks for investment", "Investment self-funded", "Investment bank-funded", "Finance = top obstacle"]
            for i, (grp, col) in enumerate(zip(kenya["groups"], [BLUE, PINK, GREY])):
                vals = [v[i] for v in comp.values()]
                fig.add_trace(go.Bar(y=short, x=vals, name=grp, orientation="h", marker=dict(color=col, cornerradius=3),
                                     text=[f"{v:.0f}%" for v in vals], textposition="outside",
                                     hovertemplate=grp + "<br>%{y}: %{x:.1f}%<extra></extra>"))
            fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(range=[0, 112], ticksuffix="%")
            st.plotly_chart(layout(fig, 430), width="stretch")
    with c2:
        with st.container(key="card_ksize"):
            card_head("Smaller firms are left behind", "Firms with a bank loan, by size")
            fig = go.Figure(go.Bar(x=bs["sizes"], y=bs["Firms with a bank loan (%)"], marker=dict(color=[PINK, BLUE, NAVY], cornerradius=5),
                                   text=[f"{v:.0f}%" for v in bs["Firms with a bank loan (%)"]], textposition="outside",
                                   hovertemplate="%{x}: %{y:.1f}% have a bank loan<extra></extra>"))
            fig.update_yaxes(range=[0, 82], ticksuffix="%")
            st.plotly_chart(layout(fig, 250, showlegend=False), width="stretch")
        with st.container(key="card_kmean"):
            card_head("What it means for an MSME lender such as KIE")
            st.markdown("""- Firms are **banked but under-borrowed**: almost all have accounts, yet only about a third of small firms hold a loan.
- About **60% of investment is self-funded**, so the credit gap is real.
- An explainable scorecard helps a development lender **say yes to more small firms, safely**, and justify each decision.""")
    st.caption("Source: " + kenya["source"] + ". Small = 5–19 employees, medium = 20–99, large = 100+.")

# Tab 5: About
with tabs[4]:
    with st.container(key="card_about"):
        card_head("About this project")
        st.markdown(f"""
**Purpose.** Show how a small-business lender can score loan applicants consistently, explain every decision, and choose cut-offs that balance inclusion with risk.

**Data.**
- *Loan outcomes:* U.S. Small Business Administration loans approved 1987–2010 ({M['n_train'] + M['n_test']:,} loans, paid in full vs charged off), from the public "Should This Loan be Approved or Denied?" case dataset. Amounts are in USD.
- *Kenya context:* World Bank Enterprise Surveys, Kenya 2025 Country Profile.

**Method.**
- Applicant details grouped into bands, then a logistic regression converted to points (600 points = 10:1 odds of repaying; every 40 points doubles the odds).
- Validated on later years than it was trained on, and benchmarked against gradient boosting.
- Business name, bank, city and state are **not** used, and nothing known only after a default is used.

**Limitations.** These are U.S. loans, not Kenyan ones, so the scorecard illustrates the method rather than a ready-to-use Kenyan model.

**Contact.** Kevin Omondi Owuor · owuor7037@gmail.com · [Portfolio](https://kevowuor254.github.io) · [LinkedIn](https://linkedin.com/in/thekevin-owuor)
""")
