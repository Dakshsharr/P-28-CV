"""Per-hand blur index and motion at every exposure (Sec 5.3, 6.1), and the benchmark audit (O6).

hand_stats.csv : one row per (hand, N): Laplacian variance and Tenengrad on the GT hand crop, and the
                 median optical-flow displacement of the hand region across the N-frame window.
frame_blur.csv : whole-frame blur index of VISOR-annotated frames vs. random frames of the same videos.
"""
import cv2
import numpy as np
import pandas as pd

from common import DATA, EXPOSURES, HAND, RESULTS, SWEEP, EpicVideo, cohort, frame_index, load_json, video_of

STREAM_SAMPLES = 300


def sharpness(gray):
    gx, gy = cv2.Sobel(gray, cv2.CV_64F, 1, 0), cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    return cv2.Laplacian(gray, cv2.CV_64F).var(), float((gx ** 2 + gy ** 2).mean())


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def step_flows(video, t, half):
    """Optical flow between consecutive frames t-half .. t+half."""
    frames = [gray(video.frame(k)) for k in range(t - half, t + half + 1)]
    return [cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0) for a, b in zip(frames, frames[1:])]


def displacement(flows, n, box):
    """Median magnitude, inside the hand box, of the motion accumulated across the N-frame window."""
    half, mid = n // 2, len(flows) // 2
    if half == 0:
        return 0.0
    x, y, w, h = box
    total = sum(f[y:y + h, x:x + w] for f in flows[mid - half: mid + half])
    return float(np.median(np.linalg.norm(total, axis=2)))


def int_box(b):
    x, y, w, h = b
    return int(x), int(y), max(int(np.ceil(w)), 1), max(int(np.ceil(h)), 1)


def hand_rows(coco, mapping):
    hands = {}
    for a in coco["annotations"]:
        if a["category_id"] == HAND:
            hands.setdefault(a["image_id"], []).append(a)
    rows, videos = [], {}
    for im in coco["images"]:
        name, vid = im["file_name"], video_of(im["file_name"])
        video = videos.setdefault(vid, EpicVideo(vid))
        t = frame_index(mapping[vid][name[:-4] + ".jpg"])
        flows = step_flows(video, t, max(EXPOSURES) // 2) if im["id"] in hands else []
        for n in EXPOSURES:
            g = cv2.imread(str(SWEEP / f"N{n:02d}" / name), cv2.IMREAD_GRAYSCALE)
            for a in hands.get(im["id"], []):
                x, y, w, h = int_box(a["bbox"])
                lap, ten = sharpness(g[y:y + h, x:x + w]) if min(w, h) >= 8 else (np.nan, np.nan)
                rows.append({"image_id": im["id"], "ann_id": a["id"], "video": vid, "N": n,
                             "side": a.get("handside"), "contact": a.get("isincontact"),
                             "box_w": a["bbox"][2], "box_h": a["bbox"][3], "laplacian": lap, "tenengrad": ten,
                             "displacement": displacement(flows, n, (x, y, w, h))})
    return pd.DataFrame(rows)


def frame_rows(coco, mapping, seed=0):
    rng, rows = np.random.default_rng(seed), []
    annotated = {}
    for im in coco["images"]:
        annotated.setdefault(video_of(im["file_name"]), []).append(im["file_name"])
    for vid in cohort():
        video = EpicVideo(vid)
        for name in annotated.get(vid, []):
            lap, ten = sharpness(gray(video.frame(frame_index(mapping[vid][name[:-4] + ".jpg"]))))
            rows.append({"video": vid, "source": "annotated", "laplacian": lap, "tenengrad": ten})
        for t in rng.choice(np.arange(1, len(video) + 1), min(STREAM_SAMPLES, len(video)), replace=False):
            lap, ten = sharpness(gray(video.frame(int(t))))
            rows.append({"video": vid, "source": "stream", "laplacian": lap, "tenengrad": ten})
    return pd.DataFrame(rows)


def main():
    coco = load_json(SWEEP / "val_hos.json")
    mapping = load_json(DATA / "frame_mapping.json")
    RESULTS.mkdir(parents=True, exist_ok=True)
    hands = hand_rows(coco, mapping)
    hands.to_csv(RESULTS / "hand_stats.csv", index=False)
    print(hands.groupby("N")[["laplacian", "tenengrad", "displacement"]].median().round(2))
    frames = frame_rows(coco, mapping)
    frames.to_csv(RESULTS / "frame_blur.csv", index=False)
    print(frames.groupby("source")[["laplacian", "tenengrad"]].median().round(2))


if __name__ == "__main__":
    main()
