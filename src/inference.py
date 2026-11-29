"""Run a detector on every swept frame (evaluated + no-hand control) at every exposure.

Writes WORK/predictions/<method>/N<nn>.json in the shared format of metrics.py. Re-runnable per exposure.
"""
import os

import cv2

from common import EXPOSURES, SWEEP, WORK, load_json, save_json


LIMIT = int(os.environ.get("P28_LIMIT", 0))  # >0: quick smoke test on the first LIMIT frames
ONLY = [int(n) for n in os.environ["P28_EXPOSURES"].split(",")] if os.environ.get("P28_EXPOSURES") else None


def swept_frames():
    coco = load_json(SWEEP / "val_hos.json")
    frames = [(im["id"], im["file_name"]) for im in coco["images"]] + [(-1, f) for f in load_json(SWEEP / "no_hand.json")]
    return frames[:LIMIT] if LIMIT else frames


def xywh(x1, y1, x2, y2):
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def run(method, predict, exposures=EXPOSURES):
    """P28_EXPOSURES=1,3 restricts a run to some exposures, so two GPUs can share one method."""
    exposures = ONLY or exposures
    frames = swept_frames()
    for n in exposures:
        out = WORK / "predictions" / method / f"N{n:02d}.json"
        if out.exists():
            print(method, f"N={n} done already")
            continue
        dets = []
        for i, (image_id, name) in enumerate(frames):
            bgr = cv2.imread(str(SWEEP / f"N{n:02d}" / name))
            dets += [{**d, "file_name": name, "image_id": image_id} for d in predict(bgr)]
            if i % 500 == 0:
                print(f"{method} N={n}: {i}/{len(frames)}", flush=True)
        save_json(dets, out)
        print(method, f"N={n}: {len(dets)} detections on {len(frames)} frames", flush=True)
