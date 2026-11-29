"""Figures and tables for the report, all from results/ and the sweep (no recomputation of predictions).

fig1_exposures      a hand at the five exposures
fig2_degradation    hand AP50, object AP50, contact accuracy vs exposure, 95% video-bootstrap CI
fig3_contact_errors phantom (H+) and missed (H-) contact vs exposure
fig4_rank           method rank at each exposure
fig5_strata         match rate by hand size and by contact state (O4)
fig6_vs_blur        match rate against the measured blur index of the hand crop
fig7_audit          blur index of annotated frames vs the video stream (O6)
fig8_failures       hands found at N = 1 and lost at N = 15
table_main.md       main results table
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from common import DATA, EXPOSURES, FPS, RESULTS, SWEEP, load_json, save_json  # noqa: E402

FIG = RESULTS / "figures"
NAMES = {"hands23": "Hands23", "100doh": "100DOH", "visorhos": "VISOR-HOS", "frcnn": "Faster R-CNN (ours)"}
COLORS = {"hands23": "#257de0", "100doh": "#f2a600", "visorhos": "#f47230", "frcnn": "#00b894"}
MARKERS = {"hands23": "o", "100doh": "D", "visorhos": "s", "frcnn": "^"}
MS = [n * 1000 // FPS for n in EXPOSURES]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def families(df):
    return [m for m in NAMES if m in set(df.method)]


def exposure_axis(ax, ylabel):
    ax.set_xticks(MS)
    ax.set_xlabel("exposure (ms)")
    ax.set_ylabel(ylabel)


def method_lines(ax, df, metric, label_ends=True):
    ends = {}
    for m in families(df):
        d = df[df.method == m].sort_values("N")
        ax.plot(MS, d[metric], color=COLORS[m], marker=MARKERS[m], ms=5, lw=2, label=NAMES[m])
        if f"{metric}_lo" in d:
            ax.fill_between(MS, d[f"{metric}_lo"], d[f"{metric}_hi"], color=COLORS[m], alpha=0.15, lw=0)
        ends[m] = d[metric].iloc[-1]
    if label_ends:
        lo, hi = ax.get_ylim()
        gap, last = 0.07 * (hi - lo), -np.inf
        for m, y in sorted(ends.items(), key=lambda kv: kv[1]):
            y = max(y, last + gap)
            ax.annotate(NAMES[m], (MS[-1], y), xytext=(8, 0), textcoords="offset points", va="center",
                        color=INK, fontsize=8)
            last = y


def fig_exposures(hands):
    t = hands[(hands.N == 15) & hands.displacement.notna()].sort_values("displacement")
    picks = t.iloc[[len(t) // 2, 3 * len(t) // 4, 9 * len(t) // 10]] if len(t) >= 3 else t
    coco = load_json(SWEEP / "val_hos.json")
    names = {im["id"]: im["file_name"] for im in coco["images"]}
    boxes = {a["id"]: a["bbox"] for a in coco["annotations"]}
    fig, axes = plt.subplots(len(picks), len(EXPOSURES), figsize=(1.6 * len(EXPOSURES), 1.6 * len(picks)), squeeze=False)
    for r, (_, h) in enumerate(picks.iterrows()):
        x, y, w, hh = boxes[h.ann_id]
        pad = 0.4 * max(w, hh)
        for c, n in enumerate(EXPOSURES):
            img = Image.open(SWEEP / f"N{n:02d}" / names[h.image_id])
            crop = img.crop((max(x - pad, 0), max(y - pad, 0), x + w + pad, y + hh + pad))
            ax = axes[r][c]
            ax.imshow(crop)
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            if r == 0:
                ax.set_title(f"N={n} ({n * 1000 // FPS} ms)", fontsize=8, color=INK)
        axes[r][0].set_ylabel(f"{h.displacement:.0f} px", fontsize=8, color=INK2)
    fig.savefig(FIG / "fig1_exposures.png")


def fig_degradation(df):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, (metric, label) in zip(axes, [("hand_AP50", "hand AP@0.5"), ("obj_AP50", "active-object AP@0.5"),
                                           ("contact_acc", "contact-state accuracy")]):
        method_lines(ax, df, metric, label_ends=ax is axes[-1])
        exposure_axis(ax, label)
    axes[0].legend(loc="lower left")
    fig.savefig(FIG / "fig2_degradation.png")


def fig_contact_errors(df):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    for ax, (metric, label) in zip(axes, [("phantom_contact_H+", "phantom contact rate H+"),
                                           ("missed_contact_H-", "missed contact rate H-")]):
        method_lines(ax, df, metric, label_ends=ax is axes[-1])
        exposure_axis(ax, label)
    axes[0].legend(loc="upper left")
    fig.savefig(FIG / "fig3_contact_errors.png")


def fig_rank(df):
    fams = families(df)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
    for ax, (metric, label) in zip(axes, [("hand_AP50", "rank by hand AP@0.5"), ("contact_acc", "rank by contact accuracy")]):
        ranks = df[df.method.isin(fams)].pivot(index="N", columns="method", values=metric).rank(axis=1, ascending=False)
        for m in fams:
            ax.plot(MS, ranks[m], color=COLORS[m], marker=MARKERS[m], ms=6, lw=2, label=NAMES[m])
        ax.set_yticks(range(1, len(fams) + 1))
        ax.invert_yaxis()
        exposure_axis(ax, label)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(fams), fontsize=8,
               bbox_to_anchor=(0.5, 1.08))
    fig.savefig(FIG / "fig4_rank.png")


def fig_strata(hands_by_method):
    fams = [m for m in NAMES if m in hands_by_method]
    blues = ["#9ec5f4", "#4f97e8", "#1c5fab"]
    fig, axes = plt.subplots(2, len(fams), figsize=(3.4 * len(fams), 5.4), squeeze=False, sharey=True)
    for c, m in enumerate(fams):
        t = hands_by_method[m]
        area = t[t.N == 1].set_index("ann_id").box_area
        size = pd.qcut(area.rank(method="first"), 3, labels=["small", "medium", "large"])
        t = t.assign(size=t.ann_id.map(size))
        for (size, g), color in zip(t.groupby("size", observed=True), blues):
            axes[0][c].plot(MS, g.groupby("N").matched.mean().reindex(EXPOSURES), color=color, marker="o", ms=4, lw=2,
                            label=f"{size} hands")
        for state, style in [(0, "--"), (1, "-")]:
            g = t[t.contact_gt == state]
            axes[1][c].plot(MS, g.groupby("N").matched.mean().reindex(EXPOSURES), color=INK2, ls=style, marker="o",
                            ms=4, lw=2, label="in contact" if state else "not in contact")
        axes[0][c].set_title(NAMES[m], color=INK)
        for r in range(2):
            exposure_axis(axes[r][c], "hand match rate" if c == 0 else "")
        axes[0][c].set_xlabel("")
    axes[0][0].legend(fontsize=7), axes[1][0].legend(fontsize=7)
    fig.savefig(FIG / "fig5_strata.png")


def fig_vs_blur(hands_by_method):
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    pooled = pd.concat(hands_by_method.values())
    edges = np.quantile(np.log10(pooled.laplacian.dropna()), np.linspace(0, 1, 9))
    centres = (edges[:-1] + edges[1:]) / 2
    for m in [m for m in NAMES if m in hands_by_method]:
        t = hands_by_method[m].dropna(subset=["laplacian"])
        b = np.clip(np.digitize(np.log10(t.laplacian), edges) - 1, 0, len(centres) - 1)
        ax.plot(centres, t.groupby(b).matched.mean().reindex(range(len(centres))), color=COLORS[m],
                marker=MARKERS[m], ms=5, lw=2, label=NAMES[m])
    ax.set_xlabel("hand-crop sharpness, log10 Laplacian variance (sharper →)")
    ax.set_ylabel("hand match rate")
    ax.legend(fontsize=7)
    fig.savefig(FIG / "fig6_vs_blur.png")


def fig_audit():
    f = pd.read_csv(DATA / "results" / "frame_blur.csv")
    ann, stream = f[f.source == "annotated"].laplacian, f[f.source == "stream"].laplacian
    test = mannwhitneyu(ann, stream, alternative="greater")
    per_video = f.groupby(["video", "source"]).laplacian.median().unstack()
    stats = {"median_annotated": float(ann.median()), "median_stream": float(stream.median()),
             "ratio": float(ann.median() / stream.median()), "mannwhitney_p_greater": float(test.pvalue),
             "videos_annotated_sharper": int((per_video.annotated > per_video.stream).sum()),
             "videos": int(len(per_video))}
    save_json(stats, RESULTS / "audit_O6.json")
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for values, color, label in [(stream, "#9c9c9c", "random video frames"), (ann, "#257de0", "VISOR-annotated frames")]:
        x = np.sort(np.log10(values))
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=color, lw=2, label=label)
    ax.set_xlabel("frame sharpness, log10 Laplacian variance (sharper →)")
    ax.set_ylabel("cumulative share of frames")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title(f"annotated / stream median = {stats['ratio']:.2f}, one-sided p = {test.pvalue:.1e}", fontsize=8,
                 color=INK2)
    fig.savefig(FIG / "fig7_audit.png")
    return stats


def fig_failures(df, hands_by_method, k=6):
    best = df[df.N == 1].set_index("method").loc[families(df), "hand_AP50"].idxmax()
    t = hands_by_method[best]
    found = set(t[(t.N == 1) & t.matched].ann_id)
    lost = t[(t.N == 15) & ~t.matched & t.ann_id.isin(found)].sort_values("box_area", ascending=False).head(k)
    if lost.empty:
        return
    coco = load_json(SWEEP / "val_hos.json")
    names = {im["id"]: im["file_name"] for im in coco["images"]}
    boxes = {a["id"]: a["bbox"] for a in coco["annotations"]}
    fig, axes = plt.subplots(2, len(lost), figsize=(1.7 * len(lost), 3.6), squeeze=False)
    for c, (_, h) in enumerate(lost.iterrows()):
        x, y, w, hh = boxes[h.ann_id]
        pad = 0.5 * max(w, hh)
        for r, n in enumerate([1, 15]):
            crop = Image.open(SWEEP / f"N{n:02d}" / names[h.image_id]).crop(
                (max(x - pad, 0), max(y - pad, 0), x + w + pad, y + hh + pad))
            ax = axes[r][c]
            ax.imshow(crop)
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        axes[1][c].set_xlabel(f"{h.displacement:.0f} px", fontsize=8, color=INK2)
    axes[0][0].set_ylabel("N=1: found", color=INK)
    axes[1][0].set_ylabel("N=15: missed", color=INK)
    fig.suptitle(f"{NAMES[best]}: hands found at 20 ms and missed at 300 ms", fontsize=9, color=INK)
    fig.savefig(FIG / "fig8_failures.png")


def table_main(df):
    cell = lambda r, m: f"{r[m]:.3f} [{r[m + '_lo']:.2f}, {r[m + '_hi']:.2f}]" if f"{m}_lo" in r else f"{r[m]:.3f}"
    metrics = ["hand_AP50", "obj_AP50", "contact_acc", "phantom_contact_H+", "missed_contact_H-", "side_acc", "nohand_FP"]
    lines = ["| method | ms | " + " | ".join(metrics) + " |", "|" + "---|" * (len(metrics) + 2)]
    for _, r in df[df.method.isin(families(df))].sort_values(["method", "N"]).iterrows():
        lines.append(f"| {NAMES[r.method]} | {r.N * 1000 // FPS} | " + " | ".join(cell(r, m) for m in metrics) + " |")
    (RESULTS / "table_main.md").write_text("\n".join(lines) + "\n")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RESULTS / "metrics.csv")
    hands = {m: pd.read_csv(RESULTS / f"hands_{m}.csv") for m in families(df)}
    fig_exposures(pd.read_csv(DATA / "results" / "hand_stats.csv"))
    fig_degradation(df)
    fig_contact_errors(df)
    fig_rank(df)
    fig_strata(hands)
    fig_vs_blur(hands)
    print("O6 audit:", fig_audit())
    fig_failures(df, hands)
    table_main(df)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
