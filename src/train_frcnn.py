"""Family (c): Faster R-CNN R50-FPN (COCO-pretrained) fine-tuned at 640 px on the VISOR train subset.

Side and contact are folded into the class label: hand classes {left, right} x {no contact, contact} and
one object class (contacted objects). Hands of different classes overlapping one physical hand are
resolved with class-agnostic NMS. Horizontal flips are disabled because they would swap left and right.
Images with an inconclusive hand relation are left out, as in VISOR's own evaluation.
Usage: python train_frcnn.py train | infer
"""
import os
import sys
from pathlib import Path

import torch
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultPredictor, DefaultTrainer
from torchvision.ops import nms

from common import HAND, OBJECT, WORK, load_json, save_json
from inference import run, xywh

OUT = WORK / "frcnn"
CLASSES = ["hand_left_free", "hand_left_contact", "hand_right_free", "hand_right_contact", "object"]
ITERS = int(os.environ.get("P28_ITERS", 4000))


def train_dir():
    return Path(os.environ.get("P28_TRAIN") or next(Path("/kaggle/input").rglob("train/train_hos.json")).parent)


def weights():
    final = OUT / "model_final.pth"
    return final if final.exists() else next(Path("/kaggle/input").rglob("frcnn/model_final.pth"))


def remap():
    """VISOR-HOS COCO -> 5-class COCO for detectron2."""
    coco = load_json(train_dir() / "train_hos.json")
    bad = {a["image_id"] for a in coco["annotations"]
           if a["category_id"] == HAND and (a.get("isincontact") not in (0, 1) or a.get("handside") not in (0, 1))}
    anns = []
    for a in coco["annotations"]:
        if a["image_id"] in bad:
            continue
        cls = 5 if a["category_id"] == OBJECT else 1 + 2 * a["handside"] + a["isincontact"]
        anns.append({**a, "category_id": cls, "segmentation": []})
    images = [im for im in coco["images"] if im["id"] not in bad]
    path = OUT / "train_5class.json"
    save_json({"images": images, "annotations": anns,
               "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]}, path)
    print(f"training on {len(images)} images, {len(anns)} boxes ({len(bad)} images with inconclusive hands left out)")
    return path


def config():
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(CLASSES)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05
    cfg.INPUT.MIN_SIZE_TRAIN = (640,)
    cfg.INPUT.MIN_SIZE_TEST = 640
    cfg.INPUT.RANDOM_FLIP = "none"
    cfg.DATASETS.TRAIN, cfg.DATASETS.TEST = ("visor_train_5class",), ()
    cfg.DATALOADER.NUM_WORKERS = 4
    cfg.SOLVER.IMS_PER_BATCH = 8
    cfg.SOLVER.BASE_LR = 0.01
    cfg.SOLVER.MAX_ITER = ITERS
    cfg.SOLVER.STEPS = (int(ITERS * 0.7), int(ITERS * 0.9))
    cfg.SOLVER.CHECKPOINT_PERIOD = 1000
    cfg.SOLVER.AMP.ENABLED = True
    cfg.SEED = 0
    cfg.OUTPUT_DIR = str(OUT)
    return cfg


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    register_coco_instances("visor_train_5class", {}, str(remap()), str(train_dir() / "images"))
    trainer = DefaultTrainer(config())
    trainer.resume_or_load(resume=True)
    trainer.train()


def detections(inst):
    inst = inst.to("cpu")
    hand = inst.pred_classes < 4
    out = []
    h = inst[hand]
    for i in nms(h.pred_boxes.tensor, h.scores, 0.5).tolist():
        c = int(h.pred_classes[i])
        out.append({"category_id": HAND, "bbox": xywh(*h.pred_boxes.tensor[i].tolist()), "score": float(h.scores[i]),
                    "side": c // 2, "contact": c % 2})
    o = inst[~hand]
    out += [{"category_id": OBJECT, "bbox": xywh(*b), "score": s, "side": None, "contact": None}
            for b, s in zip(o.pred_boxes.tensor.tolist(), o.scores.tolist())]
    return out


def infer():
    cfg = config()
    cfg.MODEL.WEIGHTS = str(weights())
    predictor = DefaultPredictor(cfg)
    with torch.no_grad():
        run("frcnn", lambda bgr: detections(predictor(bgr)["instances"]))


if __name__ == "__main__":
    {"train": train, "infer": infer}[sys.argv[1]]()
