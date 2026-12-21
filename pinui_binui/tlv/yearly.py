"""Year by year instead of 3-year snapshots: one row per building for every year T, target = enters renewal in T+1.

Same data, features, models and measures as model.py / benchmark.py / train_vs_test.py; only the time setup differs.
  python tlv/yearly.py            # rows for 2010-2024, backtest 2013-2024, train vs test, 95% ranges
  python tlv/yearly.py --ci 0     # skip the bootstrap
Train on every year whose outcome is already known at the test year (t + 1 <= T): no outcome from the future.
Last test year 2024 -> outcomes in 2025 (2026 is still incomplete). Everything goes to data/tlv/yearly/, apart from
the snapshot results.
"""
import argparse
import numpy as np
import pandas as pd
import model as M
import benchmark as B
from train_vs_test import scores

H = 1
YEARS = range(2010, 2025)  # last year: outcome in 2025
FIRST_TEST = 2013          # 3 training years before the first test, as the snapshot backtest
OUT = M.D / "yearly"
MODELS = ["random", "rule", "v1-like", "hgb", "xgboost", "lightgbm"]


def rows():
    f = OUT / "yearly_rows.csv.gz"
    if not f.exists():  # ponytail: cache; delete the file after build.py or model.py changes
        M.H = H  # snapshot() reads the horizon from model.py
        P = M.setup()
        t = pd.concat([M.snapshot(T, P) for T in YEARS])
        t[["oid_mivne", "T", "y", "event_id", "event_year"] + B.FEATS].to_csv(f, index=False)
    t = pd.read_csv(f)
    t[B.CAT] = pd.Categorical(t[B.CAT])
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ci", type=int, default=1000)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t = rows()
    print(t.groupby("T").agg(rows=("y", "size"), positives=("y", "sum"),
                             projects=("event_id", lambda e: e[t.loc[e.index, "y"] == 1].nunique())).T.to_string())
    res, sc, tvt = [], [], []
    for T in range(FIRST_TEST, max(YEARS) + 1):
        tr, te = t[t["T"] <= T - H], t[t["T"] == T]
        both = pd.concat([tr, te])
        for name in MODELS:
            seeds = [0] if name == "rule" else range(a.seeds)
            ps = [B.predict(name, tr, both, B.FEATS, s) for s in seeds]
            pte = [p[len(tr):] for p in ps]
            res.append({"test_T": T, "train_pos": int(tr.y.sum()), "model": name,
                        **pd.DataFrame([B.metrics(te, p) for p in pte]).mean().round(3)})
            sc.append(pd.DataFrame({"model": name, "oid_mivne": te.oid_mivne.values, "T": T, "score": np.mean(pte, axis=0)}))
            if name in ("hgb", "xgboost", "lightgbm"):  # seed 0, top 5% per year
                for part, d, s in [("train", tr, ps[0][:len(tr)]), ("test", te, ps[0][len(tr):])]:
                    tvt.append({"test_T": T, "model": name, "set": part, **scores(d, pd.Series(s, index=d.index))})
        print(T, "done", flush=True)

    r = pd.DataFrame(res)
    tot = r.groupby("model", sort=False)[["projects", "found@5%", "found@10%", "hits@100"]].sum().round(1)
    tot["mean AUC"] = r.groupby("model", sort=False).AUC.mean().round(3)
    tot["mean AP"] = r.groupby("model", sort=False).AP.mean().round(4)
    pd.set_option("display.width", 200)
    print("\n", r.to_string(index=False), "\n\ntotals over test years (seed-averaged):\n", tot.to_string())
    v = pd.DataFrame(tvt)
    g = v.groupby(["model", "set"]).agg(AUC=("AUC", "mean"), AP=("AP", "mean"), TP=("TP", "sum"), positives=("positives", "sum"))
    g["recall@5%"] = g.TP / g.positives
    print("\ntrain vs test (mean over test years):\n", g.round(3).to_string())

    r.to_csv(OUT / "results.csv", index=False)
    tot.to_csv(OUT / "totals.csv")
    v.round(4).to_csv(OUT / "train_vs_test.csv", index=False)
    pd.concat(sc).to_csv(OUT / "scores_yearly.csv", index=False)
    if a.ci:
        B.ci(t, OUT, a.ci)  # writes OUT/ci.csv
    print("saved to", OUT)


if __name__ == "__main__":
    main()
