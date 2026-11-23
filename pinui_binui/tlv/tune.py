"""Hyperparameter tuning with scikit-learn's GridSearchCV, on time windows (never shuffled rows).

  python tlv/tune.py                      # all three models
  python tlv/tune.py lightgbm             # one model
Search: train 2010-13 -> score 2016, train 2010-16 -> score 2019, best mean average precision wins.
The last window (test 2022, outcomes 2023-2025) is not in the search; it is the final test, tuned vs benchmark
defaults over 3 seeds. Writes data/tlv/benchmark/tuning_grid_<model>.csv and tuning_final.csv.
"""
import sys
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import average_precision_score
import benchmark as B

OUT = B.Path(__file__).parent.parent / "data/tlv/benchmark"
# small grid on purpose (48 settings per model, 2026-11-23: a 360-setting one took too long): depth, learning rate, trees.
# Goes down to 25 trees because an earlier search picked its smallest count (50). Everything else stays as in benchmark.py
SHARED = {"max_depth": [2, 3, 4, 6], "learning_rate": [.03, .05, .1]}
TREES = [25, 50, 100, 300]
GRIDS = {"hgb": {**SHARED, "max_iter": TREES}, "xgboost": {**SHARED, "n_estimators": TREES},
         "lightgbm": {**SHARED, "n_estimators": TREES}}
DEFAULTS = {n: {"max_depth": 4, "learning_rate": .05, "max_iter" if n == "hgb" else "n_estimators": 300} for n in GRIDS}


def make(name, spw, seed=0, **p):
    if name == "hgb":
        # early_stopping off: its validation split is random rows, not time
        return HistGradientBoostingClassifier(categorical_features="from_dtype", class_weight="balanced",
                                              early_stopping=False, l2_regularization=1.0, random_state=seed, **p)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(subsample=.8, colsample_bytree=.8, scale_pos_weight=spw, tree_method="hist", enable_categorical=True,
                             random_state=seed, n_jobs=1, **p)
    from lightgbm import LGBMClassifier
    return LGBMClassifier(num_leaves=15, subsample=.8, subsample_freq=1, colsample_bytree=.8, class_weight="balanced",
                          random_state=seed, n_jobs=1, verbose=-1, **p)


def windows(T, snaps):
    """(train rows, test rows) per window: every snapshot before the test one. The last snapshot never appears."""
    T = T.reset_index(drop=True)
    cv = [(T.index[T.isin(snaps[:i])].values, T.index[T == snaps[i]].values) for i in range(2, len(snaps) - 1)]
    for tr, te in cv:
        assert T[tr].max() < T[te].min() and snaps[-1] not in set(T[tr]) | set(T[te]), "window looks into the future"
    return cv


def main():
    models = sys.argv[1:] or list(GRIDS)
    t, feats = B.load(OUT.parent / "export/tlv_training_rows.csv")
    snaps = sorted(t["T"].unique())
    tune, final = t[t["T"] < snaps[-1]].reset_index(drop=True), t[t["T"] == snaps[-1]]
    cv = windows(tune["T"], snaps)
    print("windows:", [(sorted(tune["T"][tr].unique().tolist()), tune["T"][te].unique().tolist()) for tr, te in cv],
          "final test:", snaps[-1])
    spw = (tune.y == 0).sum() / tune.y.sum()

    rows = []
    for name in models:
        gs = GridSearchCV(make(name, spw), GRIDS[name], scoring="average_precision", cv=cv, n_jobs=-1, refit=False)
        gs.fit(tune[feats], tune.y)
        g = pd.DataFrame(gs.cv_results_)
        g = g[[c for c in g if c.startswith("param_")] + ["split0_test_score", "split1_test_score", "mean_test_score"]]
        g.columns = [c.replace("param_", "").replace("split0_test_score", "AP_2016").replace("split1_test_score", "AP_2019")
                     .replace("mean_test_score", "AP_mean") for c in g]
        g = g.sort_values("AP_mean", ascending=False).round(4)
        g.to_csv(OUT / f"tuning_grid_{name}.csv", index=False)
        best = gs.cv_results_["params"][gs.best_index_]
        dflt = [average_precision_score(tune.y[te], make(name, spw, **DEFAULTS[name]).fit(tune[feats].iloc[tr], tune.y[tr])
                                        .predict_proba(tune[feats].iloc[te])[:, 1]) for tr, te in cv]
        print(f"\n{name}: {len(g)} settings, best {best}\n  default AP per window {[round(x, 4) for x in dflt]}\n", g.head(5).to_string(index=False), flush=True)
        for label, p in [("default", DEFAULTS[name]), ("tuned", best)]:
            r = pd.DataFrame([B.metrics(final, make(name, spw, s, **p).fit(tune[feats], tune.y).predict_proba(final[feats])[:, 1])
                              for s in range(3)])
            rows.append({"model": name, "setting": label, "params": str(p),
                         "AP_search": gs.best_score_ if label == "tuned" else sum(dflt) / len(dflt), **r.mean()})
    f = pd.DataFrame(rows).round(4)
    print(f"\nfinal test, {snaps[-1]} (not in the search), mean of 3 seeds:\n", f.drop(columns="params").to_string(index=False))
    f.to_csv(OUT / "tuning_final.csv", index=False)


if __name__ == "__main__":
    main()
