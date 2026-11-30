"""How well each model does on the rows it learned from (train) vs the next, unseen snapshot (test).

  python tlv/train_vs_test.py          # HistGradientBoosting, XGBoost, LightGBM at benchmark settings
  python tlv/train_vs_test.py sizes    # LightGBM, depth x number of trees -> train_vs_test_sizes.csv
A big gap = overfitting. "Predicted renewal" = top 5% of scores within each snapshot year (same cut-off as the
benchmark). Seed 0. Writes data/tlv/benchmark/train_vs_test.csv.
"""
import sys
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
import benchmark as B

TOP = .05
MODELS = ["hgb", "xgboost", "lightgbm"]


def scores(d, s):
    """Precision, recall, lift and the confusion matrix at the top 5% of each year, plus AUC and AP."""
    pred = s.groupby(d["T"].values).rank(pct=True).values > 1 - TOP
    y = d.y.values == 1
    tp, fp, fn, tn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum(), (~pred & ~y).sum()
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    return {"rows": len(d), "positives": y.sum(), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": prec, "recall": rec, "lift": prec / y.mean(), "AUC": roc_auc_score(y, s), "AP": average_precision_score(y, s)}


def sizes(t, feats, snaps):
    """Train and test performance of LightGBM for each tree depth and number of trees (seed 0, 3 windows).
    num_leaves = 2^depth - 1 so a deeper tree really is bigger (benchmark.py caps leaves at 15)."""
    from lightgbm import LGBMClassifier
    rows = []
    for depth in [1, 2, 3, 4, 6, 8]:
        for i in range(2, len(snaps)):
            tr, te = t[t["T"].isin(snaps[:i])], t[t["T"] == snaps[i]]
            m = LGBMClassifier(n_estimators=max(TREES), max_depth=depth, num_leaves=max(2, 2 ** depth - 1), learning_rate=.05,
                               subsample=.8, subsample_freq=1, colsample_bytree=.8, class_weight="balanced",
                               random_state=0, verbose=-1).fit(tr[feats], tr.y)
            for n in TREES:  # one fit, scored after n trees
                for part, d in [("train", tr), ("test", te)]:
                    s = pd.Series(m.predict_proba(d[feats], num_iteration=n)[:, 1], index=d.index)
                    rows.append({"depth": depth, "trees": n, "test_T": snaps[i], "set": part, **scores(d, s),
                                 "projects found@5%": B.metrics(d, s.values)["found@5%"] if part == "test" else None})
        print("depth", depth, "done", flush=True)
    r = pd.DataFrame(rows)
    g = r.groupby(["depth", "trees", "set"]).agg(AUC=("AUC", "mean"), AP=("AP", "mean"), TP=("TP", "sum"),
                                                  positives=("positives", "sum"), found=("projects found@5%", "sum"))
    g["recall"] = g.TP / g.positives
    w = g[["AUC", "AP", "recall"]].unstack("set")
    w.columns = [f"{a} {b}" for a, b in w.columns]
    w["projects found@5% (test, of 76)"] = g.xs("test", level="set").found
    w = w.reset_index().round(3)
    w.to_csv(B.Path(__file__).parent.parent / "data/tlv/benchmark/train_vs_test_sizes.csv", index=False)
    print(w.to_string(index=False))


TREES = [25, 100, 300, 1000]


def main():
    t, feats = B.load(B.Path(__file__).parent.parent / "data/tlv/export/tlv_training_rows.csv")
    snaps = sorted(t["T"].unique())
    if sys.argv[1:] == ["sizes"]:
        return sizes(t, feats, snaps)
    rows = []
    for i in range(2, len(snaps)):
        tr, te = t[t["T"].isin(snaps[:i])], t[t["T"] == snaps[i]]
        both = pd.concat([tr, te])
        for name in MODELS:
            s = pd.Series(B.predict(name, tr, both, feats, 0), index=both.index)  # fit on train, score train + test
            for part, d in [("train", tr), ("test", te)]:
                rows.append({"test_T": snaps[i], "model": name, "set": part, **scores(d, s.loc[d.index])})
    r = pd.DataFrame(rows)
    r.round(4).to_csv(B.Path(__file__).parent.parent / "data/tlv/benchmark/train_vs_test.csv", index=False)
    pd.set_option("display.width", 200)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    # ponytail: one check that the confusion matrix adds up; the rest is sklearn
    import numpy as np
    d = pd.DataFrame({"T": [1] * 40, "y": [1] * 4 + [0] * 36}); s = pd.Series(np.arange(40, 0, -1.0))
    c = scores(d, s)
    assert (c["TP"], c["FP"], c["FN"], c["TN"]) == (2, 0, 2, 36) and c["precision"] == 1 and c["recall"] == .5, c
    main()
