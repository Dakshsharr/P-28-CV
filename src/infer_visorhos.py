"""Family (b): VISOR-HOS PointRend with released weights.

  hos    : hands (side, contact) + contacted objects, linked by the official offset post-processing
  active : hands + every active object
Usage: python infer_visorhos.py hos|active
"""
import sys

from common import DATA, HAND, OBJECT, WORK, sh
from inference import run, xywh

sys.path.insert(0, str(DATA / "tools" / "VISOR-HOS"))
import hos  # noqa: E402,F401  registers HOSROIHeads
from detectron2.config import get_cfg  # noqa: E402
from detectron2.engine import DefaultPredictor  # noqa: E402
from detectron2.projects import point_rend  # noqa: E402
from hos.evaluation.hos_postprocessing import hos_postprocessing  # noqa: E402

WEIGHTS = {"hos": "https://www.dropbox.com/s/bfu94fpft2wi5sn/model_final_hos.pth?dl=1",
           "active": "https://www.dropbox.com/s/j2tsvjgneyaggy4/model_final_active.pth?dl=1"}


def build(mode):
    weights = WORK / "checkpoints" / f"model_final_{mode}.pth"
    if not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        sh(f"wget -q -O {weights} '{WEIGHTS[mode]}'")
    cfg = get_cfg()
    point_rend.add_pointrend_config(cfg)
    cfg.merge_from_file(str(DATA / "tools" / "VISOR-HOS" / "configs" / mode / f"{mode}_pointrend_rcnn_R_50_FPN_1x.yaml"))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 2
    cfg.MODEL.POINT_HEAD.NUM_CLASSES = 2
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05  # detectron2 default, as in the official evaluation
    cfg.MODEL.WEIGHTS = str(weights)
    return DefaultPredictor(cfg)


def detections(inst, mode):
    """The active model has no side/contact heads, so those fields are None for it."""
    inst = inst.to("cpu")
    hands = inst[inst.pred_classes == 0]
    linked = hos_postprocessing(inst) if mode == "hos" else inst
    objects = linked[linked.pred_classes == 1] if len(linked) else None
    sides = hands.pred_handsides.argmax(1).tolist() if hands.has("pred_handsides") else [None] * len(hands)
    contacts = hands.pred_contacts.argmax(1).tolist() if hands.has("pred_contacts") else [None] * len(hands)
    out = [{"category_id": HAND, "bbox": xywh(*box), "score": score, "side": side, "contact": contact}
           for box, score, side, contact in zip(hands.pred_boxes.tensor.tolist(), hands.scores.tolist(), sides, contacts)]
    if objects is not None:
        out += [{"category_id": OBJECT, "bbox": xywh(*box), "score": score, "side": None, "contact": None}
                for box, score in zip(objects.pred_boxes.tensor.tolist(), objects.scores.tolist())]
    return out


def main(mode):
    predictor = build(mode)
    run("visorhos" if mode == "hos" else "visorhos_active", lambda bgr: detections(predictor(bgr)["instances"], mode))


if __name__ == "__main__":
    main(sys.argv[1])
