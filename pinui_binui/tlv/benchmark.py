"""Benchmark models on the Tel Aviv renewal data, same windows and metrics for every model.

Needs only data/tlv/export/tlv_training_rows.csv (written by tlv/export.py), so it runs anywhere, including Colab.
  python tlv/benchmark.py xgboost lightgbm          # here, CPU
  python tlv/benchmark.py tabpfn --csv tlv_training_rows.csv --out .   # Colab with a GPU
Models: random, rule, v1-like, hgb (current model.py setup), xgboost, lightgbm, tabpfn.
Windows: train on every snapshot before the test snapshot (needs 2 or more), target = renewal in T+1..T+3.
Each stochastic model runs --seeds times; metrics are averaged over seeds.
Confidence ranges: every run also saves each row's score (mean over seeds) as scores_<models>.csv, then bootstraps all
scores_*.csv in --out (--ci draws, 0 = skip) into ci.csv. Only recompute the ranges: python tlv/benchmark.py --ci-only
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

# explicit list (export.py checks it equals model.FEATS): a new CSV column must never become a feature by accident
FEATS = ["year", "floors", "height", "footprint_m2", "est_units", "pillars", "asbestos", "parcel_m2", "parcel_far",
         "n_bldg_parcel", "preserved", "landuse", "share_70plus", "pop_per_dunam", "arnona_zone", "dist_rail_T",
         "rel_price_T", "price_trend_T", "n_events_300m_T", "dist_event_T"]
CAT = "landuse"
V1_LIKE = ["year", "floors", "footprint_m2", "parcel_m2", "parcel_far", "rel_price_T", "n_events_300m_T", "dist_event_T"]
TABPFN_MAX = 10_000  # TabPFN v2 is built for up to 10k training rows


def load(csv):
    t = pd.read_csv(csv)
    t[CAT] = pd.Categorical(t[CAT])  # rare classes are already "other"
    return t, FEATS


def metrics(te, p):
    y, p = te.y.values, pd.Series(p, index=te.index)
    pct = p.rank(pct=True)
    best = pct[te.y == 1].groupby(te.loc[te.y == 1, "event_id"]).max()  # a project counts once, by its best building
    top = np.argsort(-p.values)
    return {"AUC": roc_auc_score(y, p), "AP": average_precision_score(y, p), "projects": len(best),
            "found@5%": (best >= .95).sum(), "found@10%": (best >= .90).sum(), "hits@100": y[top[:100]].sum()}


def ci(t, out, draws, seed=0):
    """Bootstrap 95% ranges of the totals over the test windows, and of each model minus random on the same draws.
    Per window and draw: projects are drawn with replacement (all buildings of a drawn project come along, so a
    project's buildings stay together), buildings that did not enter renewal are drawn one by one."""
    files = sorted(Path(out).glob("scores_*.csv"))
    sc = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(["model", "oid_mivne", "T"], keep="last")
    wide = sc.pivot_table(index=["oid_mivne", "T"], columns="model", values="score").reset_index()
    d = t[["oid_mivne", "T", "y", "event_id"]].merge(wide, on=["oid_mivne", "T"])
    models = [m for m in wide.columns if m not in ("oid_mivne", "T")]
    assert "random" in models, "ci needs the random baseline (run without --no-reference once)"
    rng, res = np.random.default_rng(seed), []
    for T, w in d.groupby("T"):
        w = w.reset_index(drop=True)
        pos, neg = w.index[w.y == 1], w.index[w.y == 0].values
        proj = {e: g.values for e, g in pd.Series(pos, index=w.event_id[pos]).groupby(level=0)}
        keys = list(proj)
        for b in range(draws + 1):  # b = 0 is the data as it is: the point estimate
            if b == 0:
                rows, eid = w.index.values, w.event_id.values
            else:
                pick = rng.integers(len(keys), size=len(keys))
                prow = [proj[keys[k]] for k in pick]
                rows = np.concatenate(prow + [rng.choice(neg, size=len(neg))])
                eid = np.concatenate([np.full(len(r), f"{keys[k]}#{j}") for j, (k, r) in enumerate(zip(pick, prow))]
                                     + [np.full(len(neg), None)])  # a project drawn twice counts twice
            te = pd.DataFrame({"y": w.y.values[rows], "event_id": eid})
            for m in models:
                res.append({"T": T, "b": b, "model": m, **metrics(te, w[m].values[rows])})
    r = pd.DataFrame(res)
    tot = r.groupby(["b", "model"]).agg(**{k: (k, "sum") for k in ["found@5%", "found@10%", "hits@100"]},
                                        AUC=("AUC", "mean"), AP=("AP", "mean")).reset_index()
    tot = tot.set_index(["model", "b"]).sort_index()
    diff = tot.sub(tot.loc["random"], level="b")  # same draw, so the difference is paired
    rows = []
    for m in models:
        for k in ["found@5%", "found@10%", "hits@100", "AUC", "AP"]:
            e, dm = tot.loc[m, k], diff.loc[m, k]
            rows.append({"model": m, "measure": k, "value": e.loc[0], "low": e.iloc[1:].quantile(.025),
                         "high": e.iloc[1:].quantile(.975), "minus random": dm.loc[0], "diff low": dm.iloc[1:].quantile(.025),
                         "diff high": dm.iloc[1:].quantile(.975), "share of draws above random": (dm.iloc[1:] > 0).mean()})
    c = pd.DataFrame(rows).round(4)
    c.to_csv(Path(out) / "ci.csv", index=False)
    print(f"\n95% ranges, {draws} bootstrap draws, totals over {r['T'].nunique()} windows (scores averaged over seeds):\n",
          c.to_string(index=False))
    return c


def predict(name, tr, te, feats, seed):
    pos, neg = tr.y.sum(), len(tr) - tr.y.sum()
    if name == "random":
        return np.random.default_rng(seed).random(len(te))
    if name == "rule":  # old, big plot, little built
        return ((te.year.fillna(1970) < 1975).astype(int) + te.parcel_m2.rank(pct=True).fillna(.5)
                - te.parcel_far.rank(pct=True).fillna(.5)).values
    if name in ("hgb", "v1-like"):
        from sklearn.ensemble import HistGradientBoostingClassifier
        f = V1_LIKE if name == "v1-like" else feats
        m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                           categorical_features="from_dtype", class_weight="balanced", random_state=seed)
        return m.fit(tr[f], tr.y).predict_proba(te[f])[:, 1]
    if name == "xgboost":
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          scale_pos_weight=neg / pos, tree_method="hist", enable_categorical=True,
                          random_state=seed, n_jobs=-1)
        return m.fit(tr[feats], tr.y).predict_proba(te[feats])[:, 1]
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        m = LGBMClassifier(n_estimators=300, max_depth=4, num_leaves=15, learning_rate=0.05, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", random_state=seed, verbose=-1)
        return m.fit(tr[feats], tr.y).predict_proba(te[feats])[:, 1]
    if name == "tabpfn":
        import torch
        from tabpfn import TabPFNClassifier
        # ponytail: one sample per seed (all positives + random negatives up to 10k); ensemble samples if it helps
        keep = pd.concat([tr[tr.y == 1], tr[tr.y == 0].sample(TABPFN_MAX - pos, random_state=seed)])
        X = lambda d: d[feats].assign(**{CAT: d[CAT].cat.codes})
        m = TabPFNClassifier(device="cuda" if torch.cuda.is_available() else "cpu", random_state=seed,
                             categorical_features_indices=[feats.index(CAT)])
        return m.fit(X(keep), keep.y).predict_proba(X(te))[:, 1]
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=["xgboost", "lightgbm"])
    ap.add_argument("--csv", default=Path(__file__).parent.parent / "data/tlv/export/tlv_training_rows.csv")
    ap.add_argument("--out", default=Path(__file__).parent.parent / "data/tlv/benchmark")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--no-reference", action="store_true", help="skip random, rule, v1-like, hgb")
    ap.add_argument("--ci", type=int, default=1000, help="bootstrap draws for the confidence ranges (0 = skip)")
    ap.add_argument("--ci-only", action="store_true", help="only recompute ci.csv from the saved scores")
    a = ap.parse_args()
    if a.ci_only:
        return ci(load(a.csv)[0], a.out, a.ci)
    models = ([] if a.no_reference else ["random", "rule", "v1-like", "hgb"]) + a.models

    t, feats = load(a.csv)
    snaps = sorted(t["T"].unique())
    rows, scores = [], []
    for i in range(2, len(snaps)):
        tr, te = t[t["T"].isin(snaps[:i])], t[t["T"] == snaps[i]]
        for name in models:
            seeds = [0] if name == "rule" else range(a.seeds)
            ps = [predict(name, tr, te, feats, s) for s in seeds]
            r = pd.DataFrame([metrics(te, p) for p in ps]).mean()
            scores.append(pd.DataFrame({"model": name, "oid_mivne": te.oid_mivne.values, "T": snaps[i], "score": np.mean(ps, axis=0)}))
            rows.append({"test_T": snaps[i], "train_pos": int(tr.y.sum()), "model": name, **r.round(3)})
            print(rows[-1], flush=True)
    r = pd.DataFrame(rows)
    tot = r.groupby("model", sort=False)[["projects", "found@5%", "found@10%", "hits@100"]].sum()
    tot = tot.round(1)
    tot["mean AUC"] = r.groupby("model", sort=False).AUC.mean().round(3)
    print("\n", r.to_string(index=False), "\n\ntotals over windows (seed-averaged):\n", tot.to_string())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / f"results_{'_'.join(a.models)}.csv", index=False)
    pd.concat(scores).to_csv(out / f"scores_{'_'.join(a.models)}.csv", index=False)
    print("saved", out / f"results_{'_'.join(a.models)}.csv", "and scores")
    if a.ci and not a.no_reference:  # Colab TabPFN runs: copy scores_tabpfn.csv here, then --ci-only
        ci(t, out, a.ci)


if __name__ == "__main__":
    main()
