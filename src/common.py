"""Shared paths, constants and small helpers."""
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("P28_WORK", "/kaggle/working"))   # writable outputs
DATA = Path(os.environ.get("P28_DATA", WORK))                 # prepared data (read-only input on GPU runs)
EPIC = Path(os.environ.get("P28_EPIC", "/tmp/ek"))

VISOR_URL = "https://data.bris.ac.uk/datasets/2v6cgv1x04ol22qp9rm9x2j6a7"
VISOR = WORK / "epick_visor" / "GroundTruth-SparseAnnotations"
TOOLS = WORK / "tools"
COCO = DATA / "tools" / "VISOR-HOS" / "datasets"
SWEEP = DATA / "sweep"
RESULTS = WORK / "results"

EXPOSURES = [1, 3, 5, 9, 15]
FPS = 50
EPIC_SIZE = (456, 256)  # released rgb_frames (w, h); verified in controls.py
HAND, OBJECT = 1, 2     # COCO category ids written by VISOR-HOS


def cohort():
    return [l.strip() for l in open(REPO / "cohort.txt") if l.strip() and not l.startswith("#")]


def sh(cmd, cwd=None):
    print("$", cmd, flush=True)
    if subprocess.run(cmd, shell=True, cwd=cwd).returncode:
        raise SystemExit(f"command failed: {cmd}")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def video_of(name):
    return Path(name).name.rsplit("_frame_", 1)[0]


def frame_index(name):
    return int(Path(name).stem.split("_")[-1])


def visor_items(raw):
    """Frame entries of a raw VISOR per-video annotation file."""
    if isinstance(raw, dict) and "video_annotations" in raw:
        return raw["video_annotations"]
    raise SystemExit(f"unexpected VISOR json layout, top-level keys: {list(raw)[:10]}")


def load_gt(mode):
    """Evaluation ground truth for the sweep. Zero-area boxes (a few VISOR glitches) cannot be matched even by
    themselves, so they are dropped; the count is reported by controls.py."""
    coco = load_json(SWEEP / f"val_{mode}.json")
    keep = [a for a in coco["annotations"] if a["bbox"][2] > 0 and a["bbox"][3] > 0]
    return {**coco, "annotations": keep}, len(coco["annotations"]) - len(keep)


def scale_coco(coco, size, keep=None, rename=None):
    """Rescale boxes/polygons to `size`; optionally keep a subset of images and rename files."""
    w, h = size
    images, factors = [], {}
    for im in coco["images"]:
        if keep is not None and im["id"] not in keep:
            continue
        factors[im["id"]] = (w / im["width"], h / im["height"])
        name = rename(im["file_name"]) if rename else im["file_name"]
        images.append({**im, "file_name": name, "width": w, "height": h})
    anns = []
    for a in coco["annotations"]:
        if a["image_id"] not in factors:
            continue
        sx, sy = factors[a["image_id"]]
        x, y, bw, bh = a["bbox"]
        seg = a.get("segmentation")
        seg = [[c * (sx if i % 2 == 0 else sy) for i, c in enumerate(p)] for p in seg] if isinstance(seg, list) else []
        anns.append({**a, "bbox": [x * sx, y * sy, bw * sx, bh * sy], "area": a["area"] * sx * sy, "segmentation": seg})
    return {**coco, "images": images, "annotations": anns}


class EpicVideo:
    """Random access to the released EPIC-KITCHENS rgb_frames tar of one video."""

    def __init__(self, vid):
        path = EPIC / "EPIC-KITCHENS" / vid[:3] / "rgb_frames" / f"{vid}.tar"
        self.tar = tarfile.open(path)
        self.members = {Path(m.name).name: m for m in self.tar.getmembers() if m.name.endswith(".jpg")}

    def __len__(self):
        return len(self.members)

    def frame(self, i):
        data = self.tar.extractfile(self.members[f"frame_{i:010d}.jpg"]).read()
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
