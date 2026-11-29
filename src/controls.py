"""Gate 1 checks that need no detector (Sec 6.4, Gate 1).

1. identity  : at N = 1 the swept frame equals the released EPIC frame exactly
2. join      : the VISOR frame matches EPIC frame t better than t-3..t+3 (frame mapping is correct)
3. monotonic : blur index on GT hand crops rises with N (both Laplacian and Tenengrad)
4. scorer    : feeding ground truth back as predictions gives AP = 1.0
5. size      : released frames are EPIC_SIZE
"""
import random
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from common import (COCO, DATA, EPIC_SIZE, HAND, OBJECT, RESULTS, SWEEP, EpicVideo, frame_index, load_gt,
                    load_json, save_json, video_of)
from metrics import coco_ap, coco_from

JOIN_SAMPLES, JOIN_RANGE = 300, 3


def check_identity_and_join(coco, mapping):
    videos, same, offsets = {}, 0, []
    sample = set(random.Random(0).sample(range(len(coco["images"])), min(JOIN_SAMPLES, len(coco["images"]))))
    for i, im in enumerate(coco["images"]):
        stem, vid = im["file_name"][:-4], video_of(im["file_name"])
        video = videos.setdefault(vid, EpicVideo(vid))
        t = frame_index(mapping[vid][stem + ".jpg"])
        released = video.frame(t)
        same += np.array_equal(np.asarray(Image.open(SWEEP / "N01" / im["file_name"]).convert("RGB")), released)
        if i in sample:
            visor = np.asarray(Image.open(COCO / "epick_visor_coco_hos" / "val" / f"{stem}.jpg").convert("RGB"))
            visor = cv2.resize(visor, EPIC_SIZE, interpolation=cv2.INTER_AREA).astype(np.float64)
            err = {o: np.abs(visor - video.frame(t + o)).mean() for o in range(-JOIN_RANGE, JOIN_RANGE + 1)}
            offsets.append(min(err, key=err.get))
    return same, released.shape[1::-1], offsets


def check_scorer(mode):
    data, dropped = load_gt(mode)
    gt = coco_from(data)
    dets = [{**a, "score": 1.0} for a in gt.dataset["annotations"]]
    return {"ap": {c: coco_ap(gt, dets, c) for c in (HAND, OBJECT)}, "zero_area_boxes_dropped": dropped}


def scorer_pass(scorer):
    return all(ap == (1.0, 1.0) for m in scorer.values() for ap in m["ap"].values())


def main_scorer_only():
    """Re-run check 4 alone (needs only the sweep annotations, not the EPIC frames)."""
    scorer = {m: check_scorer(m) for m in ("hos", "active")}
    save_json({"pass": scorer_pass(scorer), **scorer}, RESULTS / "gate1_scorer.json")
    print(f"scorer     {'PASS' if scorer_pass(scorer) else 'FAIL'}  {scorer}")


def main():
    coco = load_json(SWEEP / "val_hos.json")
    same, size, offsets = check_identity_and_join(coco, load_json(DATA / "frame_mapping.json"))
    blur = pd.read_csv(RESULTS / "hand_stats.csv").groupby("N")[["laplacian", "tenengrad"]].median()
    scorer = {m: check_scorer(m) for m in ("hos", "active")}

    n = len(coco["images"])
    checks = {
        "identity": {"pass": same == n, "equal": same, "frames": n},
        "join": {"pass": offsets.count(0) == len(offsets), "offset_counts": {str(o): offsets.count(o) for o in set(offsets)}},
        "monotonic": {"pass": bool(blur.diff().dropna().lt(0).all().all()),
                      "median_by_N": blur.round(2).to_dict()},
        "scorer": {"pass": scorer_pass(scorer), **scorer},
        "size": {"pass": tuple(size) == EPIC_SIZE, "released": list(size)},
    }
    save_json(checks, RESULTS / "gate1.json")
    for name, c in checks.items():
        print(f"{name:10s} {'PASS' if c['pass'] else 'FAIL'}  {({k: v for k, v in c.items() if k != 'pass'})}")


if __name__ == "__main__":
    main_scorer_only() if sys.argv[1:] == ["scorer"] else main()
