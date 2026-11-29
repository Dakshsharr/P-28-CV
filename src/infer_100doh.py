"""Family (a): 100DOH hand-object detector (Shan et al. CVPR 2020), 100K+ego weights.

The released code needs custom CUDA ops that do not build on current PyTorch, so we run the
pure-PyTorch port (same architecture and weights) with a one-line fix: its detect() returned the hand
detections twice instead of (hands, objects). Gate 1 compares N = 1 output with EPIC's released detections.

Contact: 100DOH states P (portable object) and F (stationary object) -> in contact; N, S, O -> not.
"""
import os
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import sys  # noqa: E402

import numpy as np  # noqa: E402

from common import (DATA, EPIC_SIZE, HAND, OBJECT, RESULTS, SWEEP, TOOLS, WORK, cohort, frame_index,  # noqa: E402
                    load_json, save_json, sh, video_of)
from inference import run, xywh  # noqa: E402
from metrics import IOU_MATCH, SCORE_THR, iou  # noqa: E402

PORT = "https://github.com/larsrpe/hand_object_detector_pytorch"
THRESH = 0.05
OBJECT_CONTACT_STATES = {3, 4}


def install(weights):
    repo = TOOLS / "hand_object_detector_pytorch"
    if not repo.exists():
        sh(f"git clone -q {PORT} {repo}")
        sh(f"sed -i 's/return hand_dets,hand_dets/return hand_dets,obj_dets/' {repo}/handobdet/hand_object_detector.py")
    target = repo / "handobdet" / "models" / "res101_handobj_100K" / "pascal_voc" / "faster_rcnn_1_8_132028.pth"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.symlink_to(weights)
    sys.path.insert(0, str(repo))
    from handobdet import HandObjectDetector
    return HandObjectDetector(input_format="BGR", tresh_obj=THRESH, thresh_hands=THRESH)


def detections(hand_dets, obj_dets):
    out = []
    for d in hand_dets if hand_dets is not None else []:
        out.append({"category_id": HAND, "bbox": xywh(*d[:4]), "score": float(d[4]),
                    "side": int(d[9]), "contact": int(int(d[5]) in OBJECT_CONTACT_STATES)})
    for d in obj_dets if obj_dets is not None else []:
        out.append({"category_id": OBJECT, "bbox": xywh(*d[:4]), "score": float(d[4]), "side": None, "contact": None})
    return out


def released_hands(vid):
    """EPIC's released 100DOH hand boxes for one video, by frame number, in EPIC pixel coordinates."""
    from epic_kitchens.hoa import load_detections
    frames = {}
    for f in load_detections(DATA / "epic_hand_objects" / f"{vid}.pkl"):
        boxes = [(h.bbox.left, h.bbox.top, h.bbox.right, h.bbox.bottom) for h in f.hands if h.score >= SCORE_THR]
        frames[f.frame_number] = boxes
    coords = [c for b in frames.values() for box in b for c in box]
    scale = EPIC_SIZE if coords and max(coords) <= 1.0 else (1, 1)
    return {k: [xywh(l * scale[0], t * scale[1], r * scale[0], b * scale[1]) for l, t, r, b in v]
            for k, v in frames.items()}


def compare_released():
    """Gate 1: share of released hand boxes reproduced (IoU >= 0.5) by our N = 1 run, and vice versa."""
    ours = {}
    for d in load_json(WORK / "predictions" / "100doh" / "N01.json"):
        if d["category_id"] == HAND and d["score"] >= SCORE_THR and d["image_id"] != -1:
            ours.setdefault(d["file_name"], []).append(d["bbox"])
    mapping = load_json(DATA / "frame_mapping.json")
    names = [im["file_name"] for im in load_json(SWEEP / "val_hos.json")["images"]]
    found = covered = n_rel = n_ours = 0
    for vid in cohort():
        if not (DATA / "epic_hand_objects" / f"{vid}.pkl").exists():
            continue
        rel = released_hands(vid)
        for name in (n for n in names if video_of(n) == vid):
            r = rel.get(frame_index(mapping[vid][name[:-4] + ".jpg"]), [])
            o = ours.get(name, [])
            found += sum(any(iou(a, b) >= IOU_MATCH for b in o) for a in r)
            covered += sum(any(iou(a, b) >= IOU_MATCH for b in r) for a in o)
            n_rel, n_ours = n_rel + len(r), n_ours + len(o)
    result = {"released_hands": n_rel, "our_hands": n_ours,
              "released_reproduced": found / max(n_rel, 1), "ours_in_released": covered / max(n_ours, 1)}
    save_json(result, RESULTS / "gate1_100doh.json")
    print("Gate 1, 100DOH vs released detections:", {k: round(v, 3) if isinstance(v, float) else v
                                                     for k, v in result.items()})


def main():
    weights = Path(os.environ.get("P28_HOD_WEIGHTS") or next(Path("/kaggle/input").rglob("faster_rcnn_1_8_132028.pth")))
    detector = install(weights)
    run("100doh", lambda bgr: detections(*detector.detect(bgr)))
    compare_released()


if __name__ == "__main__":
    np.random.seed(0)
    main()
