"""Demo video with live overlays: the same clip at N = 1 (20 ms) and N = 9 (180 ms), detector run on every frame.

Boxes: left hand blue, right hand orange, contacted object green; hand labels show side, contact and score.
Usage: python demo.py [visorhos|hands23|100doh|frcnn] [video_id] [seconds]
"""
import subprocess
import sys

import cv2
import numpy as np

from common import EPIC, FPS, HAND, WORK, EpicVideo, sh
from download import clone
from metrics import SCORE_THR

N_BLUR = 9
SCALE = 2
BGR = {"left": (224, 125, 37), "right": (48, 114, 244), "object": (148, 184, 0)}


def predictor(method):
    if method == "visorhos":
        import infer_visorhos
        p = infer_visorhos.build("hos")
        return lambda bgr: infer_visorhos.detections(p(bgr)["instances"], "hos")
    if method == "hands23":
        import infer_hands23
        p = infer_hands23.build()
        return lambda bgr: infer_hands23.detections(p(bgr)["instances"])
    if method == "100doh":
        import infer_100doh
        from pathlib import Path
        d = infer_100doh.install(next(Path("/kaggle/input").rglob("faster_rcnn_1_8_132028.pth")))
        return lambda bgr: infer_100doh.detections(*d.detect(bgr))
    import train_frcnn
    from detectron2.engine import DefaultPredictor
    cfg = train_frcnn.config()
    cfg.MODEL.WEIGHTS = str(train_frcnn.weights())
    p = DefaultPredictor(cfg)
    return lambda bgr: train_frcnn.detections(p(bgr)["instances"])


def ensure_video(vid):
    if not (EPIC / "EPIC-KITCHENS" / vid[:3] / "rgb_frames" / f"{vid}.tar").exists():
        sh(f"python epic_downloader.py --rgb-frames --specific-videos {vid} --output-path {EPIC}",
           cwd=clone("epic-kitchens/epic-kitchens-download-scripts"))
    return EpicVideo(vid)


def draw(bgr, dets, title):
    img = cv2.resize(bgr, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)
    for d in dets:
        if d["score"] < SCORE_THR:
            continue
        x, y, w, h = (int(v * SCALE) for v in d["bbox"])
        if d["category_id"] == HAND:
            side = "right" if d["side"] == 1 else "left"
            color, label = BGR[side], f"{side[0].upper()} {'contact' if d['contact'] else 'free'} {d['score']:.2f}"
        else:
            color, label = BGR["object"], "object"
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y, th + 6)
        cv2.rectangle(img, (x, ty - th - 6), (x + tw + 6, ty), color, -1)
        cv2.putText(img, label, (x + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (img.shape[1], 28), (25, 25, 25), -1)
    cv2.putText(img, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (239, 239, 239), 1, cv2.LINE_AA)
    return img


def main(method="visorhos", vid="P07_103", seconds=15):
    video = ensure_video(vid)
    predict = predictor(method)
    half = N_BLUR // 2
    start = max(1 + half, len(video) // 2 - seconds * FPS // 2)
    frames = range(start, min(start + seconds * FPS, len(video) - half))
    raw = WORK / "demo" / f"demo_{method}_{vid}_raw.mp4"
    raw.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    window = [video.frame(k).astype(np.float64) for k in range(frames[0] - half, frames[0] + half + 1)]
    for k in frames:
        sharp = cv2.cvtColor(window[half].astype(np.uint8), cv2.COLOR_RGB2BGR)
        blurred = cv2.cvtColor(np.rint(np.mean(window, axis=0)).astype(np.uint8), cv2.COLOR_RGB2BGR)
        panel = np.hstack([draw(sharp, predict(sharp), f"{vid}  N=1 (20 ms)"),
                           draw(blurred, predict(blurred), f"N={N_BLUR} ({N_BLUR * 1000 // FPS} ms)  {method}")])
        if writer is None:
            writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 25, panel.shape[1::-1])
        writer.write(panel)
        window = window[1:] + [video.frame(k + half + 1).astype(np.float64)] if k + half + 1 <= len(video) else window
    writer.release()
    final = raw.with_name(raw.name.replace("_raw", ""))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "23", "-pix_fmt", "yuv420p", str(final)], check=True)
    raw.unlink()
    print("demo written:", final, f"({len(frames)} frames, played at half speed)")


if __name__ == "__main__":
    main(*sys.argv[1:2], *sys.argv[2:3], *[int(a) for a in sys.argv[3:4]])
