"""Exposure sweep, Eq. (1): x(N) is the mean of the N consecutive EPIC frames centred on the annotated frame t.

Applied to every evaluated VISOR frame and to VISOR frames with no hand (no-hand control).
Runs at the released EPIC frame size; COCO boxes are rescaled to match.
"""
from collections import defaultdict

import numpy as np
from PIL import Image

from common import (COCO, DATA, EPIC_SIZE, EXPOSURES, RESULTS, SWEEP, VISOR, EpicVideo, cohort, frame_index,
                    load_json, save_json, scale_coco, video_of, visor_items)

HALF = max(EXPOSURES) // 2


def no_hand_frames(vid):
    names = []
    for item in visor_items(load_json(VISOR / "annotations" / "val" / f"{vid}.json")):
        entities = item["annotations"]
        if not any(e["name"] in ("left hand", "right hand") or e.get("on_which_hand") for e in entities):
            names.append(item["image"]["name"])
    return names


def sweep_video(vid, names, mapping):
    video, skipped = EpicVideo(vid), []
    for name in names:
        t = frame_index(mapping[vid][name])
        if t - HALF < 1 or t + HALF > len(video):
            skipped.append(name)
            continue
        stack = np.stack([video.frame(k) for k in range(t - HALF, t + HALF + 1)]).astype(np.float64)
        for n in EXPOSURES:
            x = stack[HALF - n // 2: HALF + n // 2 + 1].mean(axis=0)
            Image.fromarray(np.rint(x).astype(np.uint8)).save(SWEEP / f"N{n:02d}" / f"{name[:-4]}.png")
    return skipped


def complete(stem):
    return all((SWEEP / f"N{n:02d}" / f"{stem}.png").exists() for n in EXPOSURES)


def main():
    for n in EXPOSURES:
        (SWEEP / f"N{n:02d}").mkdir(parents=True, exist_ok=True)
    mapping = load_json(DATA / "frame_mapping.json")
    hos = load_json(COCO / "epick_visor_coco_hos" / "annotations" / "val.json")
    evaluated = defaultdict(list)
    for im in hos["images"]:
        evaluated[video_of(im["file_name"])].append(im["file_name"])

    summary = {}
    for vid in cohort():
        nohand = no_hand_frames(vid)
        skipped = sweep_video(vid, list(dict.fromkeys(evaluated[vid] + nohand)), mapping)
        summary[vid] = {"evaluated": len(evaluated[vid]), "no_hand": len(nohand), "skipped_at_edges": len(skipped)}
        print(vid, summary[vid], flush=True)

    to_png = lambda f: f[:-4] + ".png"
    for mode in ["hos", "active"]:
        coco = load_json(COCO / f"epick_visor_coco_{mode}" / "annotations" / "val.json")
        keep = {im["id"] for im in coco["images"] if complete(im["file_name"][:-4])}
        save_json(scale_coco(coco, EPIC_SIZE, keep, to_png), SWEEP / f"val_{mode}.json")
    nohand = sorted(to_png(n) for v in cohort() for n in no_hand_frames(v) if complete(n[:-4]))
    save_json(nohand, SWEEP / "no_hand.json")
    save_json(summary, RESULTS / "sweep_summary.json")
    print(f"sweep set: {len(keep)} evaluated frames, {len(nohand)} no-hand frames, 5 exposures each")


if __name__ == "__main__":
    main()
