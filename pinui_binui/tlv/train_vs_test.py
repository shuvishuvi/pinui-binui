"""How well each model does on the rows it learned from (train) vs the next, unseen snapshot (test).

  python tlv/train_vs_test.py
A big gap = overfitting. "Predicted renewal" = top 5% of scores within each snapshot year (same cut-off as the
benchmark). Seed 0. Writes data/tlv/benchmark/train_vs_test.csv.
"""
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


def main():
    t, feats = B.load(B.Path(__file__).parent.parent / "data/tlv/export/tlv_training_rows.csv")
    snaps = sorted(t["T"].unique())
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
