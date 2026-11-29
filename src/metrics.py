"""Metrics shared by every method (Sec 6.1).

Predictions use one format for all families, a flat list of
{"file_name", "image_id", "category_id", "bbox": [x, y, w, h], "score", "side": 0/1/None, "contact": 0/1/None}
(image_id is -1 for no-hand control frames, which are not part of the COCO set).
"""
import contextlib
import io

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from common import HAND

IOU_MATCH = 0.5
SCORE_THR = 0.5  # operating point for matching, contact and false-positive rates (AP uses all scores)


def coco_from(dataset):
    coco = COCO()
    coco.dataset = dataset
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def coco_ap(gt, dets, category_id):
    """(AP50, AP50:95) for one category, pycocotools bbox evaluation."""
    ids = set(gt.getImgIds())
    dets = [d for d in dets if d["category_id"] == category_id and d["image_id"] in ids]
    if not dets:
        return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes([{k: d[k] for k in ("image_id", "category_id", "bbox", "score")} for d in dets]), "bbox")
        ev.params.catIds = [category_id]
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return float(ev.stats[1]), float(ev.stats[0])


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def hand_table(gt, dets):
    """One row per GT hand: matched at IoU >= 0.5 (greedy by score) and the predicted side/contact."""
    preds = {}
    for d in dets:
        if d["category_id"] == HAND and d["score"] >= SCORE_THR:
            preds.setdefault(d["image_id"], []).append(d)
    rows = []
    for img_id in gt.getImgIds():
        hands = [a for a in gt.loadAnns(gt.getAnnIds(imgIds=img_id)) if a["category_id"] == HAND]
        free = list(range(len(hands)))
        matched = {}
        for p in sorted(preds.get(img_id, []), key=lambda d: -d["score"]):
            scores = [(iou(hands[i]["bbox"], p["bbox"]), i) for i in free]
            best = max(scores, default=(0.0, None))
            if best[0] >= IOU_MATCH:
                matched[best[1]] = (p, best[0])
                free.remove(best[1])
        for i, a in enumerate(hands):
            p, v = matched.get(i, (None, 0.0))
            rows.append({"image_id": img_id, "ann_id": a["id"], "side_gt": a.get("handside"),
                         "contact_gt": a.get("isincontact"), "box_area": a["bbox"][2] * a["bbox"][3],
                         "matched": p is not None, "iou": v,
                         "side_pred": p.get("side") if p else None, "contact_pred": p.get("contact") if p else None})
    return pd.DataFrame(rows)


def hand_summary(table):
    """Match rate, side accuracy, contact accuracy on matched hands, and H+ / H- (Eq. 2, 3)."""
    t = table[table.contact_gt.isin([0, 1])]
    m = t[t.matched]
    rate = lambda s: float(s.mean()) if len(s) else np.nan
    return {
        "match_rate": rate(t.matched),
        "side_acc": rate(m.side_pred == m.side_gt),
        "contact_acc": rate(m.contact_pred == m.contact_gt),
        "phantom_contact_H+": rate(m[m.contact_gt == 0].contact_pred == 1),
        "missed_contact_H-": rate(m[m.contact_gt == 1].contact_pred == 0),
        "n_hands": len(t), "n_matched": len(m),
    }


def false_positive_rate(dets, files):
    """Share of no-hand frames with at least one hand prediction above the operating threshold."""
    hit = {d["file_name"] for d in dets if d["category_id"] == HAND and d["score"] >= SCORE_THR}
    return float(np.mean([f in hit for f in files])) if files else np.nan
