import numpy as np, pandas as pd, json
exec(open("train.py").read().split("# Time-based split")[0])
sc = json.load(open("app/data/scorecard.json"))
s = np.full(len(df), sc["base"])
for f in sc["features"]:
    s += df[f].map(sc["points"][f]).fillna(0).values
df["score_bin"] = (s // 10 * 10).astype(int)
dims = ["year", "sector", "business", "location", "term_band", "amt_band"]
cube = df.groupby(dims).agg(loans=("default", "size"), defaults=("default", "sum"), amount=("amount", "sum")).reset_index()
cube["year"] = cube.year.astype(int)
print(len(cube), cube.loans.sum())
cube.to_csv("app/data/cube.csv.gz", index=False, compression="gzip")
# Score bins by period for the decision-mix donut
mix = df.assign(period=np.where(df.year <= 2004, "1987–2004", "2005–2010")).groupby(["period", "score_bin"]).agg(loans=("default", "size"), defaults=("default", "sum")).reset_index()
mix.to_csv("app/data/score_mix.csv", index=False)
