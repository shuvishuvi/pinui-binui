"""Charts for checking the Tel Aviv dataset. Run from pinui_binui/: python docs-explain/make_charts.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
EXP = HERE.parent / "data" / "tlv" / "export"
OUT = HERE / "charts"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10,
})

t = pd.read_csv(EXP / "tlv_training_rows.csv")
b = pd.read_csv(EXP / "tlv_buildings.csv")
SKIP = {"T", "y", "lat", "lon", "oid_mivne", "event_year", "score", "ms_gush_vechelka", "ms_ezor"}
num = [c for c in t.select_dtypes("number").columns if c not in SKIP]


def fences(s):
    q1, q3 = s.quantile([.25, .75])
    return q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)


def save(fig, name):
    fig.savefig(OUT / name, dpi=130, bbox_inches="tight")
    plt.close(fig)


# 1. Histogram of every feature: median line, 3xIQR outlier fences, log count axis so rare tails show
cols = 4
rows = -(-len(num) // cols)
fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 2.8))
for ax, c in zip(axes.flat, num):
    s = t[c].dropna()
    ax.hist(s, bins=50, color=BLUE, edgecolor="#fcfcfb", linewidth=0.3)
    ax.set_yscale("log")
    med = s.median()
    ax.axvline(med, color=INK, ls="--", lw=1.2)
    lo, hi = fences(s)
    out = ((s < lo) | (s > hi)).mean() * 100
    for f in (lo, hi):
        if s.min() < f < s.max():
            ax.axvline(f, color=ORANGE, lw=1.2)
    ax.set_title(f"{c}\nmedian {round(med, 2):g} | outliers {out:.1f}% | missing {t[c].isna().mean():.1%}", loc="left")
for ax in axes.flat[len(num):]:
    ax.remove()
fig.suptitle(f"Every feature (training rows, n={len(t):,}). Dashed = median, orange = 3xIQR outlier fence. Count axis is log.",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.97])
save(fig, "01_histograms.png")

# 2. Missing values per column
miss = (t[num].isna().mean() * 100).sort_values()
miss = miss[miss > 0]
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(miss.index, miss.values, color=BLUE, height=0.6)
for i, v in enumerate(miss.values):
    ax.text(v + 1, i, f"{v:.1f}%", va="center", color=MUTED)
ax.set_xlim(0, 110)
ax.set_xlabel("% of rows missing")
ax.set_title(f"Missing values (most: {miss.index[-1]}, {miss.iloc[-1]:.1f}%)", loc="left")
save(fig, "02_missing.png")

# 3. Positives vs negatives per feature (box plots, outliers hidden; log scale for skewed columns)
few = [c for c in num if t[c].nunique() <= 5]  # codes and 0/1 flags: box plots say nothing, see chart 09
cont = [c for c in num if c not in few]
rows = -(-len(cont) // cols)
fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 2.6))
for ax, c in zip(axes.flat, cont):
    groups = [t.loc[t.y == k, c].dropna() for k in (0, 1)]
    bp = ax.boxplot(groups, labels=["y=0", "y=1"], showfliers=False, patch_artist=True, widths=0.5,
                    medianprops={"color": INK})
    for patch, col in zip(bp["boxes"], (BLUE, ORANGE)):
        patch.set_facecolor(col); patch.set_alpha(0.6)
    if all(len(g) for g in groups) and t[c].min() > 0 and t[c].skew() > 3:
        ax.set_yscale("log")
    ax.set_title(c, loc="left")
for ax in axes.flat[len(cont):]:
    ax.remove()
fig.suptitle("Buildings that entered renewal (y=1, orange) vs not (y=0, blue). Boxes = middle 50%, line = median.",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.97])
save(fig, "03_by_target.png")

# 4. Target over time: events per year, and positive rate per snapshot (two panels, never two y-axes)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.5))
ev = b.event_year.value_counts().sort_index()
a1.bar(ev.index, ev.values, color=BLUE, width=0.8)
a1.set_title("Buildings entering renewal, by year (2024-25 are the peak)", loc="left")
a1.set_ylabel("buildings")
rate = t.groupby("T").y.mean() * 100
a2.bar(rate.index.astype(str), rate.values, color=BLUE, width=0.6)
for x, v in zip(rate.index.astype(str), rate.values):
    a2.text(x, v + 0.03, f"{v:.1f}%", ha="center", color=MUTED)
a2.set_title("Share of rows with y=1, by snapshot year", loc="left")
a2.set_ylabel("% positive")
save(fig, "04_target_over_time.png")

# 5. Height vs floors: the two error zones, same rule as setup() in tlv/model.py
d = b.dropna(subset=["floors", "height"])
bad = (d.height < 2.5 * d.floors) | (d.height > 4 * d.floors + 12)
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(d.floors[~bad], d.height[~bad], s=6, color=BLUE, alpha=0.3, label=f"plausible ({(~bad).sum():,})")
ax.scatter(d.floors[bad], d.height[bad], s=8, color=ORANGE, alpha=0.6, label=f"implausible ({bad.sum():,})")
x = np.array([1, d.floors.max()])
for k, c, name in ((2.5, 0, "2.5 m/floor"), (4, 12, "4 m/floor + 12 m")):
    ax.plot(x, k * x + c, color=MUTED, ls="--", lw=1)
    ax.text(x[1], k * x[1] + c, f" {name}", color=MUTED, va="center")
ax.set_xlabel("floors"); ax.set_ylabel("height (m)")
ax.set_title("Height vs floors: orange points are too low or too high for their floor count", loc="left")
ax.legend(frameon=False)
save(fig, "05_height_vs_floors.png")

# 6. Built area / plot area: values above ~15 are plot-matching errors
fig, ax = plt.subplots(figsize=(7, 4.5))
hi = b.parcel_far > 15
ax.scatter(b.parcel_m2[~hi], b.parcel_far[~hi], s=6, color=BLUE, alpha=0.3, label="up to 15")
ax.scatter(b.parcel_m2[hi], b.parcel_far[hi], s=20, color=ORANGE, label=f"above 15 ({hi.sum()})")
ax.axhline(15, color=MUTED, ls="--", lw=1)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("plot area (m², log)"); ax.set_ylabel("built area / plot area (log)")
ax.set_title("parcel_far: orange points are impossible values (building matched to the wrong plot)", loc="left")
ax.legend(frameon=False)
save(fig, "06_parcel_far.png")

# 7. Year built: the 1900 placeholder spike
fig, ax = plt.subplots(figsize=(8, 3.5))
yr = b.year.dropna()
ax.hist(yr, bins=np.arange(1899.5, 2024.5, 1), color=BLUE)
n1900 = (yr == 1900).sum()
ax.annotate(f"{n1900} buildings at exactly 1900\n(placeholder for 'old, unknown')", xy=(1900, n1900),
            xytext=(1910, ax.get_ylim()[1] * 0.75), color=INK, arrowprops={"arrowstyle": "->", "color": MUTED})
ax.set_xlabel("year built"); ax.set_ylabel("buildings")
ax.set_title(f"Year built ({b.year.isna().sum():,} missing). Most stock is 1950s-70s.", loc="left")
save(fig, "07_year_built.png")

# 8. Correlation between features: shows redundant groups (floors / height / units)
cc = ["y"] + num  # target first, so its row and column sit on the edges
corr = t[cc].corr(method="spearman")
fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cc))); ax.set_xticklabels(cc, rotation=90)
ax.set_yticks(range(len(cc))); ax.set_yticklabels(cc)
ax.grid(False)
for i in range(len(cc)):
    for j in range(len(cc)):
        v = corr.iat[i, j]
        if i != j and (abs(v) >= 0.5 or (0 in (i, j) and abs(v) >= 0.03)):
            ax.text(j, i, f"{v:.2f}" if 0 in (i, j) else f"{v:.1f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.75 else INK)
fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman correlation")
ax.set_title("Feature correlation, target y in the first row (labels where |r| >= 0.5; on the y row >= 0.03)", loc="left")
save(fig, "08_correlation.png")

# 10. Each feature vs the target: Spearman correlation with y. Small values are normal with a 0.9% target
r = t[num].corrwith(t.y, method="spearman").dropna().sort_values()
fig, ax = plt.subplots(figsize=(7, 6))
ax.barh(r.index, r.values, color=[ORANGE if v < 0 else BLUE for v in r.values], height=0.6)
for i, v in enumerate(r.values):
    ax.text(v + (0.002 if v >= 0 else -0.002), i, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right",
            fontsize=7, color=MUTED)
ax.axvline(0, color=INK, lw=0.8)
lim = abs(r).max() * 1.35
ax.set_xlim(-lim, lim)
ax.set_xlabel("Spearman correlation with y (blue = more renewal, orange = less)")
ax.set_title("How each feature moves with the target", loc="left")
save(fig, "10_target_correlation.png")

# 11. Renewal rate by decile of each feature: shows shape (not just direction), e.g. peaks in the middle
fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 2.5), sharey=True)
base = t.y.mean() * 100
dec = [c for c in cont if t[c].notna().mean() > .5]  # skip near-empty columns
for ax, c in zip(axes.flat, dec):
    s = t[[c, "y"]].dropna()
    q = pd.qcut(s[c].rank(method="first"), 10, labels=False)  # rank first: ties (many zeros) still split into 10
    rate = s.groupby(q).y.mean() * 100
    ax.bar(rate.index + 1, rate.values, color=BLUE, width=0.7)
    ax.axhline(base, color=INK, ls="--", lw=1)
    ax.set_xticks([1, 5, 10]); ax.set_xticklabels(["low", "", "high"])
    ax.set_title(f"{c}  (max/min {rate.max() / max(rate.min(), 0.01):.0f}x)", loc="left")
for ax in axes.flat[len(dec):]:
    ax.remove()
fig.suptitle(f"% entering renewal in each tenth of the feature, lowest to highest (dashed = overall {base:.1f}%)",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.97])
save(fig, "11_rate_by_decile.png")

# 9. Codes and 0/1 flags: share entering renewal for each value (dashed = overall rate)
fig, axes = plt.subplots(1, len(few), figsize=(3.2 * len(few), 3), sharey=True)
for ax, c in zip(axes, few):
    r = t.groupby(t[c].fillna(-1)).y.agg(["mean", "size"])
    labels = ["missing" if v == -1 else f"{v:g}" for v in r.index]
    ax.bar(labels, r["mean"] * 100, color=BLUE, width=0.6)
    for x, (m, n) in zip(labels, r.values):
        ax.text(x, m * 100, f"n={int(n):,}", ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.axhline(t.y.mean() * 100, color=INK, ls="--", lw=1)
    ax.set_title(c, loc="left")
axes[0].set_ylabel("% rows with y=1")
fig.suptitle(f"Codes and flags: share of rows entering renewal per value (dashed = overall {t.y.mean():.1%})", x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.9])
save(fig, "09_flags_by_target.png")

print("wrote", sorted(p.name for p in OUT.glob("*.png")))
