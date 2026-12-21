"""MiniRocket on the yearly setup: each building-year row gets the last L years of its changing features as a time series.

Same rows, test years (2013-2024), training rule (t + 1 <= T) and measures as yearly.py; only the model differs.
  python tlv/rocket.py            # minirocket (ridge on the series) and minirocket+static (LightGBM), vs random/xgboost/lightgbm
Channels: the 5 features that change by year. The other 15 (building, plot, place) are fixed, so a series of them says nothing.
MiniRocket's kernels and biases are fit on rows from before the first test year only (no labels, no later data).
"""
import argparse
import numpy as np
import pandas as pd
from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.linear_model import RidgeClassifierCV
from lightgbm import LGBMClassifier
import model as M
import benchmark as B
import yearly as Y

DYN = ["rel_price_T", "price_trend_T", "n_events_300m_T", "dist_event_T", "dist_rail_T"]
L = 10                     # years per series; MiniRocket needs 9 or more
HIST = range(2001, 2010)   # extra years, only as series history for the first test years
NEG = 40_000               # ponytail: negatives sampled for the MiniRocket models (memory); all positives kept
OUT = Y.OUT


def history():
    f = OUT / "history_rows.csv.gz"
    if not f.exists():  # ponytail: cache, delete after build.py or model.py changes (as yearly_rows)
        M.H = 1
        P = M.setup()
        pd.concat([M.snapshot(T, P) for T in HIST])[["oid_mivne", "T"] + DYN].to_csv(f, index=False)
    return pd.read_csv(f)


def series(t):
    """(rows, channels, L) array: each row's DYN values for T-L+1..T. Years the building was not a row
    (not built, not residential yet) take the nearest known year; channels are scaled on years before 2013."""
    p = pd.concat([history(), t[["oid_mivne", "T"] + DYN]])
    yrs = np.arange(min(HIST), max(Y.YEARS) + 1)
    early = p[p["T"] < Y.FIRST_TEST]
    X = []
    for c in DYN:
        w = p.pivot(index="oid_mivne", columns="T", values=c).reindex(columns=yrs)
        w = w.ffill(axis=1).bfill(axis=1).fillna(early[c].median())  # building with no value ever: typical value
        w = (w - early[c].mean()) / early[c].std()
        a = w.loc[t.oid_mivne].to_numpy(np.float32)
        col = (t["T"].to_numpy() - yrs[0])[:, None] + np.arange(-L + 1, 1)  # T-L+1..T
        X.append(np.take_along_axis(a, col, axis=1))
    return np.stack(X, axis=1)


def sample(tr, seed):
    neg = tr.index[tr.y == 0]
    keep = np.random.default_rng(seed).choice(neg, min(NEG, len(neg)), replace=False)
    return np.sort(np.concatenate([tr.index[tr.y == 1], keep]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--kernels", type=int, default=1000)
    a = ap.parse_args()
    t = Y.rows().reset_index(drop=True)
    S = series(t)
    print("series", S.shape, flush=True)
    feats = {}
    for s in range(a.seeds):  # new random kernels per seed
        fit_rows = np.random.default_rng(s).choice(np.flatnonzero(t["T"] < Y.FIRST_TEST), 5000, replace=False)
        mr = MiniRocket(n_kernels=a.kernels, n_jobs=-1, random_state=s).fit(S[fit_rows])
        feats[s] = np.asarray(mr.transform(S), dtype=np.float32)
        print("seed", s, "features", feats[s].shape, flush=True)

    res, sc = [], []
    for T in range(Y.FIRST_TEST, max(Y.YEARS) + 1):
        tr, te = t[t["T"] <= T - 1], t[t["T"] == T]
        out = {}
        for name in ["random", "xgboost", "lightgbm"]:
            out[name] = [B.predict(name, tr, pd.concat([tr, te]), B.FEATS, s)[len(tr):] for s in range(a.seeds)]
        out["minirocket"], out["minirocket+static"] = [], []
        for s in range(a.seeds):
            i = sample(tr, s)
            Xtr, Xte = feats[s][i], feats[s][te.index]
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            r = RidgeClassifierCV(alphas=np.logspace(-1, 4, 10), class_weight="balanced").fit((Xtr - mu) / sd, tr.y[i])
            out["minirocket"].append(r.decision_function((Xte - mu) / sd))
            stat = lambda d: d[B.FEATS].assign(**{B.CAT: d[B.CAT].cat.codes}).to_numpy(np.float32)
            g = LGBMClassifier(n_estimators=300, max_depth=4, num_leaves=15, learning_rate=0.05, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", random_state=s, verbose=-1)
            g.fit(np.hstack([stat(tr.loc[i]), Xtr]), tr.y[i], categorical_feature=[B.FEATS.index(B.CAT)])
            out["minirocket+static"].append(g.predict_proba(np.hstack([stat(te), Xte]))[:, 1])
        for name, ps in out.items():
            res.append({"test_T": T, "train_pos": int(tr.y.sum()), "model": name,
                        **pd.DataFrame([B.metrics(te, p) for p in ps]).mean().round(3)})
            sc.append(pd.DataFrame({"model": name, "oid_mivne": te.oid_mivne.values, "T": T, "score": np.mean(ps, axis=0)}))
        print(T, "done", flush=True)

    r = pd.DataFrame(res)
    tot = r.groupby("model", sort=False)[["projects", "found@5%", "found@10%", "hits@100"]].sum().round(1)
    tot["mean AUC"] = r.groupby("model", sort=False).AUC.mean().round(3)
    tot["mean AP"] = r.groupby("model", sort=False).AP.mean().round(4)
    pd.set_option("display.width", 200)
    print("\n", r.to_string(index=False), "\n\ntotals over test years (seed-averaged):\n", tot.to_string())
    d = OUT / "rocket"
    d.mkdir(exist_ok=True)
    r.to_csv(d / "results.csv", index=False)
    tot.to_csv(d / "totals.csv")
    pd.concat(sc).to_csv(d / "scores_rocket.csv", index=False)
    B.ci(t, d, 1000)
    print("saved to", d)


if __name__ == "__main__":
    main()
