"""Score every method at every exposure (Sec 6.1-6.2) with video-level bootstrap CIs and rank analysis.

results/metrics.csv        method x N: hand AP, object AP, match rate, side/contact accuracy, H+, H-, no-hand FP
results/rank.csv           Spearman rho of the method ranking at N vs N = 1, and P(ranking changes) over resamples
results/hands_<method>.csv per GT hand x N: matched / contact outcome joined with blur index and motion (O4, figures)
results/detector_controls.json  static-scene and no-hand controls
"""
import os
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import DATA, EXPOSURES, HAND, OBJECT, RESULTS, SWEEP, WORK, load_gt, load_json, save_json, video_of
from metrics import coco_ap, coco_from, false_positive_rate, hand_summary, hand_table

B = int(os.environ.get("P28_BOOT", 100))  # bootstrap resamples over videos
STATIC_PX = 2.0    # static-scene control: hand moves less than this across the N = 15 window
CAP = 0.5          # displacement cap: fraction of the hand box width
RANK_METRICS = ["hand_AP50", "contact_acc"]


def methods():
    return sorted(p.name for p in (WORK / "predictions").iterdir()
                  if all((p / f"N{n:02d}.json").exists() for n in EXPOSURES))


def subset(dataset, videos):
    """COCO dataset restricted to (possibly repeated) videos; repeated copies get fresh ids."""
    images, anns, remap = [], [], {}
    by_video = {}
    for im in dataset["images"]:
        by_video.setdefault(video_of(im["file_name"]), []).append(im)
    anns_by_img = {}
    for a in dataset["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)
    next_img = next_ann = 1
    for copy, vid in enumerate(videos):
        for im in by_video.get(vid, []):
            remap[(copy, im["id"])] = next_img
            images.append({**im, "id": next_img})
            for a in anns_by_img.get(im["id"], []):
                anns.append({**a, "id": next_ann, "image_id": next_img})
                next_ann += 1
            next_img += 1
    return {**dataset, "images": images, "annotations": anns}, remap


def remap_dets(dets, videos, remap):
    out = []
    for copy, vid in enumerate(videos):
        out += [{**d, "image_id": remap[(copy, d["image_id"])]} for d in dets.get(vid, [])]
    return out


def score(gt_hos, gt_active, dets_hos, dets_active, nohand_dets, nohand_files):
    gt = coco_from(gt_hos)
    hand_ap50, hand_ap = coco_ap(gt, dets_hos, HAND)
    obj_ap50, obj_ap = coco_ap(gt, dets_hos, OBJECT)
    row = {"hand_AP50": hand_ap50, "hand_AP": hand_ap, "obj_AP50": obj_ap50, "obj_AP": obj_ap}
    if dets_active is not None:
        row["active_obj_AP50"], row["active_obj_AP"] = coco_ap(coco_from(gt_active), dets_active, OBJECT)
    row.update(hand_summary(hand_table(gt, dets_hos)))
    if nohand_files is not None:
        row["nohand_FP"] = false_positive_rate(nohand_dets, nohand_files)
    return row


def load_predictions(method, n):
    dets = load_json(WORK / "predictions" / method / f"N{n:02d}.json")
    by_video = {}
    for d in dets:
        if d["image_id"] != -1:
            by_video.setdefault(video_of(d["file_name"]), []).append(d)
    return by_video, [d for d in dets if d["image_id"] == -1]


def evaluate_all(videos, preds, gt_hos, gt_active, nohand_files=None):
    sub_hos, remap = subset(gt_hos, videos)
    sub_active, remap_a = subset(gt_active, videos)
    rows = []
    for (method, n), (by_video, nohand) in preds.items():
        dets = remap_dets(by_video, videos, remap)
        active = remap_dets(by_video, videos, remap_a) if method == "visorhos_active" else None
        rows.append({"method": method, "N": n,
                     **score(sub_hos, sub_active, dets, active, nohand, nohand_files)})
    return pd.DataFrame(rows)


def _resample(seed):
    rng = np.random.default_rng(seed)
    videos = list(rng.choice(VIDEOS, len(VIDEOS), replace=True))
    return evaluate_all(videos, PREDS, GT_HOS, GT_ACTIVE).assign(boot=seed)


def rank_table(df):
    """Arm C: Spearman rho between the benchmark ranking (hand AP at N = 1) and the ranking by each metric at N."""
    families = [m for m in df.method.unique() if m != "visorhos_active"]
    base = df[df.N == 1].set_index("method").loc[families, "hand_AP50"]
    rows = []
    for metric in RANK_METRICS:
        for n in EXPOSURES:
            cur = df[df.N == n].set_index("method").loc[families, metric]
            rows.append({"metric": metric, "N": n, "rho": spearmanr(base, cur).statistic,
                         "same_winner": base.idxmax() == cur.idxmax()})
    return pd.DataFrame(rows)


def winner_changes(df):
    r = rank_table(df)
    return (~r.same_winner).groupby(r.metric).any()


def hand_level(method, gt_hos):
    stats = pd.read_csv(DATA / "results" / "hand_stats.csv")
    gt = coco_from(gt_hos)
    tables = []
    for n in EXPOSURES:
        dets = load_json(WORK / "predictions" / method / f"N{n:02d}.json")
        tables.append(hand_table(gt, [d for d in dets if d["image_id"] != -1]).assign(N=n))
    t = pd.concat(tables).merge(stats[["ann_id", "N", "video", "laplacian", "tenengrad", "displacement", "box_w"]],
                                on=["ann_id", "N"], how="left")
    t["beyond_cap"] = t.displacement > CAP * t.box_w
    t["contact_correct"] = (t.contact_pred == t.contact_gt) & t.matched
    t.to_csv(RESULTS / f"hands_{method}.csv", index=False)
    return t


def detector_controls(hands, point):
    """Static hands should not degrade with N; no-hand frames should stay free of hand detections."""
    out = {}
    for method, t in hands.items():
        static_ids = set(t[(t.N == 15) & (t.displacement < STATIC_PX)].ann_id)
        s = t[t.ann_id.isin(static_ids)]
        out[method] = {
            "static_hands": len(static_ids),
            "static_match_rate_by_N": s.groupby("N").matched.mean().round(3).to_dict(),
            "beyond_cap_share_by_N": t.groupby("N").beyond_cap.mean().round(3).to_dict(),
            "nohand_FP_by_N": point[point.method == method].set_index("N").nohand_FP.round(3).to_dict(),
        }
    return out


def main():
    global VIDEOS, PREDS, GT_HOS, GT_ACTIVE
    RESULTS.mkdir(parents=True, exist_ok=True)
    (GT_HOS, _), (GT_ACTIVE, _) = load_gt("hos"), load_gt("active")
    VIDEOS = sorted({video_of(im["file_name"]) for im in GT_HOS["images"]})
    found = methods()
    print("prediction sets found:", sorted(p.name for p in (WORK / "predictions").iterdir()) if (WORK / "predictions").exists()
          else "none", "| complete (all 5 exposures):", found, flush=True)
    if not found:
        raise SystemExit("no complete prediction set in " + str(WORK / "predictions"))
    PREDS = {(m, n): load_predictions(m, n) for m in found for n in EXPOSURES}
    nohand_files = load_json(SWEEP / "no_hand.json")

    point = evaluate_all(VIDEOS, PREDS, GT_HOS, GT_ACTIVE, nohand_files)
    with get_context("fork").Pool() as pool:
        boot = pd.concat(pool.map(_resample, range(B)))
    metrics = [c for c in point.columns if c in boot.columns and c not in ("method", "N", "n_hands", "n_matched")]
    ci = boot.groupby(["method", "N"])[metrics].quantile([0.025, 0.975]).unstack()
    ci.columns = [f"{m}_{'lo' if q == 0.025 else 'hi'}" for m, q in ci.columns]
    table = point.merge(ci.reset_index(), on=["method", "N"])
    table.to_csv(RESULTS / "metrics.csv", index=False)

    ranks = rank_table(point)
    changed = pd.DataFrame([winner_changes(b) for _, b in boot.groupby("boot")]).mean()
    ranks["P_winner_changes_any_N"] = ranks.metric.map(changed)
    ranks.to_csv(RESULTS / "rank.csv", index=False)

    hands = {m: hand_level(m, GT_HOS) for m in methods()}
    save_json(detector_controls(hands, point), RESULTS / "detector_controls.json")

    cols = ["method", "N", "hand_AP50", "obj_AP50", "match_rate", "contact_acc", "phantom_contact_H+",
            "missed_contact_H-", "nohand_FP"]
    print(point[cols].round(3).to_string(index=False))
    print(ranks.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
