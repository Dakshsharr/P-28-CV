"""Figures (proposal Sec 8) and tables (Sec 6.4-6.5), from results/ and the sweep only.

fig1_design          one annotated frame at the five exposures, measured hand displacement per panel
fig2_rankings        benchmark ranking (AP at N = 1) against the ranking at each exposure
fig3_degradation     hand AP, active-object AP, contact accuracy vs exposure; sharp reference ringed, loosest
                     window (N = 15) shaded
fig4_contact_errors  crops: phantom contact, and contact caught when sharp but lost when blurred
fig5_loc_vs_state    box AP against contact accuracy per family, one point per exposure
fig6_benchmark       blur index of VISOR-annotated frames vs all frames, sweep exposures marked (O6)
figS1_strata         match rate by hand size, side and contact state (O4)
table_main.md        every metric, 95% video-bootstrap CI, and % of the method's own N = 1 value
table_rank.md        Spearman rho between the benchmark ranking and the ranking at each exposure
table_strata.md      per hand side, hand-area tertile and participant (Sec 6.5)
table_controls.md    static-scene and no-hand controls, displacement cap
"""
import random

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from common import DATA, EXPOSURES, FPS, RESULTS, SWEEP, load_gt, load_json, save_json  # noqa: E402

FIG = RESULTS / "figures"
NAMES = {"hands23": "Hands23", "100doh": "100DOH", "visorhos": "VISOR-HOS", "frcnn": "Faster R-CNN (ours)"}
COLORS = {"hands23": "#257de0", "100doh": "#f2a600", "visorhos": "#f47230", "frcnn": "#00b894"}
MARKERS = {"hands23": "o", "100doh": "D", "visorhos": "s", "frcnn": "^"}
MS = [n * 1000 // FPS for n in EXPOSURES]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
HEADLINE = [("hand_AP50", "hand AP@0.5"), ("obj_AP50", "active-object AP@0.5"), ("contact_acc", "contact accuracy")]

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


def label_ends(ax, ends):
    lo, hi = ax.get_ylim()
    gap, last = 0.07 * (hi - lo), -np.inf
    for m, y in sorted(ends.items(), key=lambda kv: kv[1]):
        y = max(y, last + gap)
        ax.annotate(NAMES[m], (MS[-1], y), xytext=(8, 0), textcoords="offset points", va="center", color=INK, fontsize=8)
        last = y


def crop(name, n, box, pad=0.5):
    x, y, w, h = box
    p = pad * max(w, h)
    return Image.open(SWEEP / f"N{n:02d}" / name).crop((max(x - p, 0), max(y - p, 0), x + w + p, y + h + p))


def bare(ax):
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)


def gt_lookup():
    coco, _ = load_gt("hos")
    return {im["id"]: im["file_name"] for im in coco["images"]}, {a["id"]: a["bbox"] for a in coco["annotations"]}


# ---------------------------------------------------------------- figures

def fig1_design(stats, names):
    t = stats[(stats.N == 15) & (stats.box_w > 40)].sort_values("displacement")
    pick = t.iloc[int(0.8 * (len(t) - 1))]
    rows = stats[stats.ann_id == pick.ann_id].set_index("N")
    _, boxes = gt_lookup()
    x, y, w, h = boxes[pick.ann_id]
    fig, axes = plt.subplots(2, len(EXPOSURES), figsize=(2.3 * len(EXPOSURES), 3.4))
    for c, n in enumerate(EXPOSURES):
        axes[0][c].imshow(Image.open(SWEEP / f"N{n:02d}" / names[pick.image_id]))
        axes[0][c].add_patch(Rectangle((x, y), w, h, fill=False, ec="#ffffff", lw=1))
        axes[0][c].set_title(f"N={n}  ({n * 1000 // FPS} ms)", fontsize=8, color=INK)
        axes[1][c].imshow(crop(names[pick.image_id], n, (x, y, w, h), 0.3))
        axes[1][c].set_xlabel(f"hand moves {rows.displacement[n]:.1f} px", fontsize=8, color=INK2)
        bare(axes[0][c]), bare(axes[1][c])
    axes[0][0].set_ylabel("= released frame", fontsize=8, color=INK2)
    fig.suptitle("One VISOR frame, annotation fixed, five exposures (N = 1 is pixel-identical to the released frame)",
                 fontsize=9, color=INK)
    fig.savefig(FIG / "fig1_design.png")


def fig2_rankings(df, ranks):
    fams = families(df)
    base = df[df.N == 1].set_index("method").loc[fams, "hand_AP50"].rank(ascending=False)
    xs = [0] + [i + 1.5 for i in range(len(EXPOSURES))]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, (metric, label) in zip(axes, [("hand_AP50", "hand AP@0.5"), ("contact_acc", "contact accuracy")]):
        at_n = df[df.method.isin(fams)].pivot(index="N", columns="method", values=metric).rank(axis=1, ascending=False)
        for m in fams:
            ax.plot(xs, [base[m]] + list(at_n[m]), color=COLORS[m], marker=MARKERS[m], ms=7, lw=2, label=NAMES[m])
        ax.axvline(0.75, color=INK2, lw=0.8, ls=":")
        ax.set_xticks(xs, ["AP @ N=1\n(benchmark)"] + [f"{ms} ms" for ms in MS])
        ax.set_title(f"ranked by {label} at each exposure", fontsize=9, color=INK)
        r = ranks[ranks.metric == metric].set_index("N").rho
        for x, n in zip(xs[2:], EXPOSURES[1:]):
            if n in r and pd.notna(r[n]):
                ax.annotate(f"ρ={r[n]:.2f}", (x, len(fams) + 0.35), ha="center", fontsize=7, color=INK2)
    axes[0].set_yticks(range(1, len(fams) + 1))
    axes[0].set_ylim(len(fams) + 0.6, 0.6)
    axes[0].set_ylabel("rank (1 = best)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(fams), bbox_to_anchor=(0.5, 1.08))
    fig.savefig(FIG / "fig2_rankings.png")


def fig3_degradation(df):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
    for ax, (metric, label) in zip(axes, HEADLINE):
        ends = {}
        for m in families(df):
            d = df[df.method == m].sort_values("N")
            ax.plot(MS, d[metric], color=COLORS[m], marker=MARKERS[m], ms=5, lw=2, label=NAMES[m])
            ax.fill_between(MS, d[f"{metric}_lo"], d[f"{metric}_hi"], color=COLORS[m], alpha=0.15, lw=0)
            ax.scatter(MS[0], d[metric].iloc[0], s=90, facecolors="none", edgecolors=COLORS[m], lw=1.5)
            ends[m] = d[metric].iloc[-1]
        ax.axvspan(MS[-2] + 0.6 * (MS[-1] - MS[-2]), MS[-1] + 15, color=GRID, alpha=0.6, lw=0)
        exposure_axis(ax, label)
        if ax is axes[-1]:
            label_ends(ax, ends)
    axes[1].annotate("longest window:\nannotation loosest", (MS[-1], axes[1].get_ylim()[1]), xytext=(-4, -4),
                     textcoords="offset points", ha="right", va="top", fontsize=7, color=INK2)
    axes[0].legend(loc="lower left", fontsize=7)
    fig.savefig(FIG / "fig3_degradation.png")


def fig4_contact_errors(df, hands, names, k=4):
    best = df[df.N == 1].set_index("method").loc[families(df), "hand_AP50"].idxmax()
    t = hands[best]
    _, boxes = gt_lookup()
    phantom = t[(t.N >= 9) & t.matched & (t.contact_gt == 0) & (t.contact_pred == 1)]
    phantom = phantom.sort_values("box_area", ascending=False).drop_duplicates("ann_id").head(k)
    sharp_ok = set(t[(t.N == 1) & t.matched & (t.contact_gt == 1) & (t.contact_pred == 1)].ann_id)
    lost = t[(t.N == 15) & (t.contact_gt == 1) & ~t.contact_correct & t.ann_id.isin(sharp_ok)]
    lost = lost.sort_values("box_area", ascending=False).head(k // 2)
    fig, axes = plt.subplots(2, k, figsize=(1.9 * k, 4.2), squeeze=False)
    for c in range(k):
        bare(axes[0][c]), bare(axes[1][c])
    for c, (_, h) in enumerate(phantom.iterrows()):
        axes[0][c].imshow(crop(names[h.image_id], int(h.N), boxes[h.ann_id]))
        axes[0][c].set_xlabel(f"{int(h.N) * 1000 // FPS} ms", fontsize=8, color=INK2)
    for i, (_, h) in enumerate(lost.iterrows()):
        for j, n in enumerate([1, 15]):
            ax = axes[1][2 * i + j]
            ax.imshow(crop(names[h.image_id], n, boxes[h.ann_id]))
            ax.set_xlabel(f"{n * 1000 // FPS} ms: " + ("contact ✓" if n == 1 else "lost"), fontsize=8, color=INK2)
    axes[0][0].set_ylabel("phantom contact\n(GT: no contact)", fontsize=8, color=INK)
    axes[1][0].set_ylabel("missed contact\n(GT: in contact)", fontsize=8, color=INK)
    fig.suptitle(f"{NAMES[best]}: both contact failure directions", fontsize=9, color=INK)
    fig.savefig(FIG / "fig4_contact_errors.png")


def fig5_loc_vs_state(df):
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    for m in families(df):
        d = df[df.method == m].sort_values("N")
        ax.plot(d.hand_AP50, d.contact_acc, color=COLORS[m], marker=MARKERS[m], ms=5, lw=2, label=NAMES[m])
        ax.annotate("", (d.hand_AP50.iloc[-1], d.contact_acc.iloc[-1]), (d.hand_AP50.iloc[-2], d.contact_acc.iloc[-2]),
                    arrowprops={"arrowstyle": "->", "color": COLORS[m], "lw": 2})
        ax.annotate("20 ms", (d.hand_AP50.iloc[0], d.contact_acc.iloc[0]), xytext=(5, 3), textcoords="offset points",
                    fontsize=7, color=INK2)
    ax.set_xlabel("hand AP@0.5 (finds the hand)")
    ax.set_ylabel("contact accuracy (knows what it is doing)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("each point is one exposure; arrows run 20 → 300 ms", fontsize=8, color=INK2)
    fig.savefig(FIG / "fig5_loc_vs_state.png")


def fig6_benchmark():
    f = pd.read_csv(DATA / "results" / "frame_blur.csv")
    ann, stream = np.log10(f[f.source == "annotated"].laplacian), np.log10(f[f.source == "stream"].laplacian)
    test = mannwhitneyu(ann, stream, alternative="greater")
    per_video = f.groupby(["video", "source"]).laplacian.median().unstack()
    pool = sorted(p.name for p in (SWEEP / "N01").glob("*.png"))
    files = random.Random(0).sample(pool, min(300, len(pool)))
    sweep = {n: np.median([np.log10(cv2.Laplacian(cv2.imread(str(SWEEP / f"N{n:02d}" / x), 0), cv2.CV_64F).var())
                           for x in files]) for n in EXPOSURES}
    stats = {"median_annotated": float(10 ** ann.median()), "median_stream": float(10 ** stream.median()),
             "ratio": float(10 ** (ann.median() - stream.median())), "mannwhitney_p_greater": float(test.pvalue),
             "videos_annotated_sharper": int((per_video.annotated > per_video.stream).sum()),
             "videos": int(len(per_video)), "sweep_median_log10_laplacian": {str(k): float(v) for k, v in sweep.items()}}
    save_json(stats, RESULTS / "audit_O6.json")
    fig, ax = plt.subplots(figsize=(6, 3.3))
    bins = np.linspace(min(stream.min(), ann.min(), min(sweep.values())) - 0.1, max(stream.max(), ann.max()) + 0.1, 40)
    ax.hist(stream, bins, density=True, histtype="step", color="#9c9c9c", lw=2, label="all frames of the 12 videos")
    ax.hist(ann, bins, density=True, histtype="step", color="#257de0", lw=2, label="VISOR-annotated frames")
    top = ax.get_ylim()[1]
    for n, v in sweep.items():
        ax.axvline(v, color=INK2, lw=0.8, ls="--")
        ax.annotate(f"{n * 1000 // FPS} ms", (v, top), xytext=(2, -10), textcoords="offset points", fontsize=7,
                    color=INK2, rotation=90, va="top")
    ax.set_xlabel("frame sharpness, log10 Laplacian variance (sharper →)")
    ax.set_ylabel("density")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax.set_title(f"annotated frames {stats['ratio']:.2f}× sharper (median); one-sided p = {test.pvalue:.1e}; "
                 f"{stats['videos_annotated_sharper']}/{stats['videos']} videos", fontsize=8, color=INK2)
    fig.savefig(FIG / "fig6_benchmark.png")
    return stats


def figS1_strata(hands):
    fams = [m for m in NAMES if m in hands]
    fig, axes = plt.subplots(3, len(fams), figsize=(3.4 * len(fams), 7.6), squeeze=False, sharey=True)
    seq = ["#9ec5f4", "#4f97e8", "#1c5fab"]
    for c, m in enumerate(fams):
        t = strata_columns(hands[m])
        panels = [("size", ["small", "medium", "large"], seq, ["-"] * 3),
                  ("side", ["left", "right"], [INK2, INK2], ["--", "-"]),
                  ("contact", ["not in contact", "in contact"], [INK2, INK2], ["--", "-"])]
        for r, (col, levels, colors, styles) in enumerate(panels):
            for level, color, style in zip(levels, colors, styles):
                g = t[t[col] == level]
                axes[r][c].plot(MS, g.groupby("N").matched.mean().reindex(EXPOSURES), color=color, ls=style,
                                marker="o", ms=4, lw=2, label=f"{level} hands" if col != "contact" else level)
            exposure_axis(axes[r][c], "hand match rate" if c == 0 else "")
            if r < 2:
                axes[r][c].set_xlabel("")
            if c == 0:
                axes[r][c].legend(fontsize=7)
        axes[0][c].set_title(NAMES[m], color=INK)
    fig.savefig(FIG / "figS1_strata.png")


# ---------------------------------------------------------------- tables

def markdown(df):
    cols = [str(c) for c in df.columns]
    rows = [" | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) for r in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + [f"| {r} |" for r in rows]) + "\n"


def strata_columns(t):
    area = t[t.N == 1].set_index("ann_id").box_area
    size = pd.qcut(area.rank(method="first"), 3, labels=["small", "medium", "large"])
    return t.assign(size=t.ann_id.map(size).astype(str), participant=t.video.str[:3],
                    side=t.side_gt.map({0: "left", 1: "right"}),
                    contact=t.contact_gt.map({0: "not in contact", 1: "in contact"}))


def summarise(g):
    m = g[g.matched]
    return pd.Series({"hands": len(g), "match_rate": g.matched.mean(),
                      "contact_acc": (m.contact_pred == m.contact_gt).mean() if len(m) else np.nan,
                      "H+": (m[m.contact_gt == 0].contact_pred == 1).mean() if (m.contact_gt == 0).any() else np.nan,
                      "H-": (m[m.contact_gt == 1].contact_pred == 0).mean() if (m.contact_gt == 1).any() else np.nan})


def table_strata(hands):
    rows = []
    for m in [m for m in NAMES if m in hands]:
        t = strata_columns(hands[m])
        for col in ["side", "size", "participant"]:
            s = t.groupby([col, "N"]).apply(summarise, include_groups=False).reset_index()
            rows.append(s.rename(columns={col: "stratum"}).assign(method=NAMES[m], by=col))
    out = pd.concat(rows)[["method", "by", "stratum", "N", "hands", "match_rate", "contact_acc", "H+", "H-"]]
    out.to_csv(RESULTS / "table_strata.csv", index=False)
    wide = out.pivot_table(index=["method", "by", "stratum"], columns="N", values="match_rate").round(3)
    wide.columns = [f"match @ {n * 1000 // FPS} ms" for n in wide.columns]
    (RESULTS / "table_strata.md").write_text(markdown(wide.reset_index()))


def table_main(df):
    def cell(r, m):
        ci = f" [{r[m + '_lo']:.2f}, {r[m + '_hi']:.2f}]" if f"{m}_lo" in r and pd.notna(r[m + "_lo"]) else ""
        return f"{r[m]:.3f}{ci}" if pd.notna(r[m]) else "–"

    metrics = ["hand_AP50", "obj_AP50", "contact_acc", "match_rate", "phantom_contact_H+", "missed_contact_H-",
               "side_acc", "nohand_FP"]
    d = df[df.method.isin(families(df))].sort_values(["method", "N"]).copy()
    for m in ["hand_AP50", "obj_AP50", "contact_acc"]:
        d[f"{m}_pct_N1"] = 100 * d[m] / d.groupby("method")[m].transform("first")
    lines = ["| method | exposure | " + " | ".join(metrics) + " | hand AP % of N=1 | contact acc % of N=1 |",
             "|" + "---|" * (len(metrics) + 4)]
    for _, r in d.iterrows():
        lines.append(f"| {NAMES[r.method]} | {r.N * 1000 // FPS} ms | " + " | ".join(cell(r, m) for m in metrics)
                     + f" | {r.hand_AP50_pct_N1:.0f}% | {r.contact_acc_pct_N1:.0f}% |")
    (RESULTS / "table_main.md").write_text("\n".join(lines) + "\n")
    d.to_csv(RESULTS / "table_main.csv", index=False)


def table_rank(ranks):
    r = ranks.copy()
    r["exposure"] = r.N * 1000 // FPS
    (RESULTS / "table_rank.md").write_text(markdown(r[["metric", "exposure", "rho", "same_winner",
                                                       "P_winner_changes_any_N"]]))


def table_controls():
    c = load_json(RESULTS / "detector_controls.json")
    lines = ["| method | static hands | static match rate by exposure | share beyond displacement cap | no-hand FP rate |",
             "|---|---|---|---|---|"]
    fmt = lambda d: ", ".join(f"{int(k) * 1000 // FPS} ms: {v:.2f}" for k, v in d.items())
    for m, v in c.items():
        if m in NAMES:
            lines.append(f"| {NAMES[m]} | {v['static_hands']} | {fmt(v['static_match_rate_by_N'])} | "
                         f"{fmt(v['beyond_cap_share_by_N'])} | {fmt(v['nohand_FP_by_N'])} |")
    (RESULTS / "table_controls.md").write_text("\n".join(lines) + "\n")


def latex_tables(df, ranks):
    """results/latex/table_main.tex and table_rank.tex, ready for \\input in the report."""
    out = RESULTS / "latex"
    out.mkdir(exist_ok=True)
    d = pd.read_csv(RESULTS / "table_main.csv")
    cols = [("hand_AP50", "Hand AP"), ("obj_AP50", "Obj AP"), ("contact_acc", "Contact"), ("match_rate", "Match"),
            ("phantom_contact_H+", "$H^{+}$"), ("missed_contact_H-", "$H^{-}$"), ("nohand_FP", "No-hand FP")]
    lines = ["\\begin{tabular}{ll" + "c" * len(cols) + "cc}\\toprule",
             "Method & ms & " + " & ".join(c for _, c in cols) + " & AP \\% & Contact \\% \\\\ \\midrule"]
    for i, (m, g) in enumerate(d.groupby("method", sort=False)):
        if i:
            lines.append("\\midrule")
        for _, r in g.iterrows():
            ci = lambda k: f"{r[k]:.2f}" + (f"\\,{{\\scriptsize[{r[k + '_lo']:.2f},{r[k + '_hi']:.2f}]}}"
                                           if k in ("hand_AP50", "contact_acc") and f"{k}_lo" in r else "")
            vals = [ci(k) if pd.notna(r[k]) else "--" for k, _ in cols]
            lines.append(f"{NAMES[m] if r.N == 1 else ''} & {r.N * 1000 // FPS} & " + " & ".join(vals)
                         + f" & {r.hand_AP50_pct_N1:.0f} & {r.contact_acc_pct_N1:.0f} \\\\")
    lines.append("\\bottomrule\\end{tabular}")
    (out / "table_main.tex").write_text("\n".join(lines) + "\n")
    r = ranks.pivot(index="metric", columns="N", values="rho")
    rows = [f"{'hand AP' if k == 'hand_AP50' else 'contact acc.'} & " + " & ".join(f"{v:.2f}" for v in r.loc[k])
            + " \\\\" for k in r.index]
    (out / "table_rank.tex").write_text("\n".join(
        ["\\begin{tabular}{l" + "c" * len(r.columns) + "}\\toprule",
         "Ranked by & " + " & ".join(f"{n * 1000 // FPS}\\,ms" for n in r.columns) + " \\\\ \\midrule", *rows,
         "\\bottomrule\\end{tabular}"]) + "\n")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RESULTS / "metrics.csv")
    ranks = pd.read_csv(RESULTS / "rank.csv")
    hands = {m: pd.read_csv(RESULTS / f"hands_{m}.csv") for m in families(df)}
    names, _ = gt_lookup()
    fig1_design(pd.read_csv(DATA / "results" / "hand_stats.csv"), names)
    fig2_rankings(df, ranks)
    fig3_degradation(df)
    fig4_contact_errors(df, hands, names)
    fig5_loc_vs_state(df)
    print("O6 audit:", fig6_benchmark())
    figS1_strata(hands)
    table_main(df)
    table_rank(ranks)
    table_strata(hands)
    table_controls()
    latex_tables(df, ranks)
    print("figures and tables in", RESULTS)


if __name__ == "__main__":
    main()
