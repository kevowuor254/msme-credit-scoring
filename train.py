import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve

SRC = "SBAnational.csv"  # Kaggle: "Should This Loan be Approved or Denied?"
OUT = "data/"

# Load and clean
df = pd.read_csv(SRC, low_memory=False)
df = df[df.MIS_Status.notna()].copy()
money = lambda s: pd.to_numeric(s.astype(str).str.replace(r"[$,\s]", "", regex=True), errors="coerce")
df["amount"] = money(df.GrAppv)
df["sba_amt"] = money(df.SBA_Appv)
df["year"] = pd.to_numeric(df.ApprovalFY.astype(str).str[:4], errors="coerce")
df["default"] = (df.MIS_Status == "CHGOFF").astype(int)
df = df[(df.year >= 1987) & (df.year <= 2010) & (df.amount > 0)]

# Sector groups
SECTORS = {"11": "Agriculture", "21": "Mining & energy", "22": "Mining & energy", "23": "Construction",
           "31": "Manufacturing", "32": "Manufacturing", "33": "Manufacturing", "42": "Wholesale trade",
           "44": "Retail trade", "45": "Retail trade", "48": "Transport & logistics", "49": "Transport & logistics",
           "51": "Information & ICT", "52": "Finance & insurance", "53": "Real estate & rental",
           "54": "Professional services", "55": "Professional services", "56": "Admin & support services",
           "61": "Education & health", "62": "Education & health", "71": "Arts & recreation",
           "72": "Accommodation & food", "81": "Other services", "92": "Other services"}
df["sector"] = df.NAICS.astype(str).str[:2].map(SECTORS).fillna("Not recorded")
df["business"] = df.NewExist.map({1.0: "Existing", 2.0: "New"}).fillna("Not recorded")
df["location"] = df.UrbanRural.map({1: "Urban", 2: "Rural"}).fillna("Not recorded")
df["revolving"] = np.where(df.RevLineCr == "Y", "Yes", "No")
df["lowdoc"] = np.where(df.LowDoc == "Y", "Yes", "No")
df["franchise"] = np.where(df.FranchiseCode > 1, "Yes", "No")
df["real_estate"] = np.where(df.Term >= 240, "Yes", "No")
df["guarantee"] = (df.sba_amt / df.amount).clip(0, 1)

# Bands for scorecard
BANDS = {
    "Term": ("term_band", [-1, 12, 36, 60, 84, 119, 239, 10000], ["≤1 yr", "1–3 yrs", "3–5 yrs", "5–7 yrs", "7–10 yrs", "10–20 yrs", "20+ yrs"]),
    "NoEmp": ("emp_band", [-1, 1, 3, 5, 10, 20, 50, 1e9], ["0–1", "2–3", "4–5", "6–10", "11–20", "21–50", "50+"]),
    "amount": ("amt_band", [0, 25e3, 50e3, 100e3, 250e3, 500e3, 1e6, 1e12], ["≤25k", "25–50k", "50–100k", "100–250k", "250–500k", "500k–1M", "1M+"]),
    "guarantee": ("guar_band", [-0.01, 0.5, 0.6, 0.75, 0.85, 1.0], ["≤50%", "50–60%", "60–75%", "75–85%", "85–100%"]),
}
for col, (name, edges, labels) in BANDS.items():
    df[name] = pd.cut(df[col], edges, labels=labels).astype(str)

FEATURES = ["sector", "business", "location", "revolving", "lowdoc", "franchise", "real_estate",
            "term_band", "emp_band", "amt_band", "guar_band"]
LABELS = {"sector": "Sector", "business": "Business age", "location": "Location", "revolving": "Revolving credit line",
          "lowdoc": "Low-documentation loan", "franchise": "Franchise", "real_estate": "Backed by real estate",
          "term_band": "Loan term", "emp_band": "Employees", "amt_band": "Loan amount (USD)", "guar_band": "Government guarantee share"}

# Time-based split
train, test = df[df.year <= 2004], df[df.year >= 2005]
Xtr, Xte = pd.get_dummies(train[FEATURES]), pd.get_dummies(test[FEATURES])
Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)

lr = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, train.default)
p_lr = lr.predict_proba(Xte)[:, 1]
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(Xtr.astype(float), train.default)
p_gb = gb.predict_proba(Xte.astype(float))[:, 1]

def ks(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))

# Scorecard points: 600 points at good:bad odds of 10:1, 40 points to double the odds
FACTOR = 40 / np.log(2)
OFFSET = 600 - FACTOR * np.log(10)
coef = dict(zip(Xtr.columns, lr.coef_[0]))
n = len(FEATURES)
points = {}
for f in FEATURES:
    cats = sorted(df[f].unique())
    points[f] = {c: float(-coef.get(f"{f}_{c}", 0.0) * FACTOR) for c in cats}
base = float(OFFSET - lr.intercept_[0] * FACTOR)

def score_rows(d):
    s = np.full(len(d), base)
    for f in FEATURES:
        s += d[f].map(points[f]).fillna(0).values
    return s

test = test.assign(score=score_rows(test), p=p_lr)
train = train.assign(score=score_rows(train))
# Score to default probability (from the model's own odds scale)
pd_of = lambda s: 1 / (1 + np.exp((s - OFFSET) / FACTOR))

metrics = {
    "train_years": "1987–2004", "test_years": "2005–2010",
    "n_train": int(len(train)), "n_test": int(len(test)),
    "default_rate_train": float(train.default.mean()), "default_rate_test": float(test.default.mean()),
    "auc_scorecard": float(roc_auc_score(test.default, p_lr)), "ks_scorecard": ks(test.default, p_lr),
    "auc_boosting": float(roc_auc_score(test.default, p_gb)), "ks_boosting": ks(test.default, p_gb),
    "score_min": float(test.score.min()), "score_max": float(test.score.max()),
}
print(json.dumps(metrics, indent=1))

# Cut-off trade-off table on the test period
rows = []
for c in range(400, 801, 10):
    a = test[test.score >= c]
    rows.append({"cutoff": c, "approval_rate": len(a) / len(test), "bad_rate_approved": a.default.mean() if len(a) else np.nan})
tradeoff = pd.DataFrame(rows)
print(tradeoff[tradeoff.cutoff % 50 == 0].round(3).to_string(index=False))
print(test.score.describe(percentiles=[.1, .25, .5, .75, .9]).round(0))

# Save artefacts for the app
import os
os.makedirs(OUT, exist_ok=True)
json.dump({"base": base, "offset": OFFSET, "factor": FACTOR, "points": points, "labels": LABELS,
           "features": FEATURES, "metrics": metrics}, open(OUT + "scorecard.json", "w"), indent=1)
tradeoff.to_csv(OUT + "tradeoff.csv", index=False)
# Score distribution for goods and bads
hist = pd.DataFrame({"score": test.score.round(-1), "default": test.default}).groupby(["score", "default"]).size().unstack(fill_value=0)
hist.columns = ["paid", "defaulted"]; hist.reset_index().to_csv(OUT + "score_dist.csv", index=False)
# Calibration by score decile
test["decile"] = pd.qcut(test.score, 10, labels=False, duplicates="drop")
cal = test.groupby("decile").agg(score=("score", "mean"), predicted=("p", "mean"), actual=("default", "mean"), n=("default", "size")).reset_index()
cal.to_csv(OUT + "calibration.csv", index=False)
# ROC curves (thinned)
roc = []
for name, p in [("Scorecard", p_lr), ("Boosting", p_gb)]:
    fpr, tpr, _ = roc_curve(test.default, p)
    idx = np.linspace(0, len(fpr) - 1, 200).astype(int)
    roc += [{"model": name, "fpr": fpr[i], "tpr": tpr[i]} for i in idx]
pd.DataFrame(roc).to_csv(OUT + "roc.csv", index=False)
# Portfolio summaries over all usable loans
summ = []
for f in ["sector", "business", "location", "term_band", "emp_band", "amt_band", "real_estate"]:
    g = df.groupby(f).agg(loans=("default", "size"), default_rate=("default", "mean"), avg_amount=("amount", "mean")).reset_index().rename(columns={f: "group"})
    g["dimension"] = LABELS[f]; summ.append(g)
pd.concat(summ).to_csv(OUT + "portfolio.csv", index=False)
full = pd.read_csv(SRC, usecols=["ApprovalFY", "MIS_Status", "GrAppv"], low_memory=False)
full = full[full.MIS_Status.notna()]
full["year"] = pd.to_numeric(full.ApprovalFY.astype(str).str[:4], errors="coerce")
full["default"] = (full.MIS_Status == "CHGOFF").astype(int)
full["amount"] = money(full.GrAppv)
yr = full[(full.year >= 1987) & (full.year <= 2010)].groupby("year").agg(loans=("default", "size"), default_rate=("default", "mean"), total_amount=("amount", "sum")).reset_index()
yr.to_csv(OUT + "by_year.csv", index=False)
print("saved")
