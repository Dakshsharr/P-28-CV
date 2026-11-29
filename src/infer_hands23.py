"""Family (a), fallback: Hands23 detector (Cheng et al. NeurIPS 2023), released weights.

The proposal's family (a) is 100DOH; its weights (Google Drive) are no longer downloadable, so the
pre-registered fallback, Hands23 from the same group, is used. Outputs follow the shared format:
hands with side and contact (contact state "object contact" -> in contact), and the first object each
hand interacts with (contacted object), as for VISOR-HOS.
"""
import os
import sys
from pathlib import Path

from common import HAND, OBJECT, TOOLS, WORK, sh
from inference import run, xywh

REPO = "https://github.com/EvaCheng-cty/hands23_detector"
WEIGHTS_URL = "https://fouheylab.eecs.umich.edu/~dandans/projects/hands23/model_weights/model_hands23.pth"
THRESH = 0.05
OBJECT_CONTACT = 3


def install():
    repo = TOOLS / "hands23_detector"
    if not repo.exists():
        sh(f"git clone -q {REPO} {repo}")
    sys.path.insert(0, str(repo))
    found = list(Path("/kaggle/input").rglob("model_hands23.pth")) if Path("/kaggle/input").exists() else []
    weights = Path(os.environ.get("P28_H23_WEIGHTS") or (found[0] if found else WORK / "checkpoints" / "model_hands23.pth"))
    if not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        sh(f"wget -q -O {weights} {WEIGHTS_URL}")
    return repo, weights


def build():
    repo, weights = install()
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    from hodetector.modeling import roi_heads  # noqa: F401  registers the Hands23 ROI heads
    cfg = get_cfg()
    cfg.merge_from_file(str(repo / "faster_rcnn_X_101_32x8d_FPN_3x_Hands23.yaml"))
    cfg.MODEL.WEIGHTS = str(weights)
    cfg.HAND = cfg.FIRSTOBJ = cfg.SECONDOBJ = THRESH
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = THRESH
    cfg.HAND_RELA, cfg.OBJ_RELA = 0.3, 0.7  # released defaults for the interaction heads
    return DefaultPredictor(cfg)


def detections(inst):
    inst = inst.to("cpu")
    boxes, classes, scores = inst.pred_boxes.tensor.tolist(), inst.pred_classes.tolist(), inst.scores.tolist()
    dz = inst.pred_dz
    out, linked = [], set()
    for i, c in enumerate(classes):
        if c != 0:
            continue
        out.append({"category_id": HAND, "bbox": xywh(*boxes[i]), "score": scores[i],
                    "side": int(dz[i, 5]), "contact": int(int(dz[i, 8]) == OBJECT_CONTACT)})
        if dz[i, 4] >= 0:
            linked.add(int(dz[i, 4]))
    out += [{"category_id": OBJECT, "bbox": xywh(*boxes[j]), "score": scores[j], "side": None, "contact": None}
            for j in sorted(linked) if classes[j] == 1]
    return out


def main():
    predictor = build()
    failures = []

    def predict(bgr):
        try:
            return detections(predictor(bgr)["instances"])
        except (RuntimeError, IndexError) as e:  # the released heads can fail on frames with no detections
            failures.append(str(e)[:80])
            return []

    run("hands23", predict)
    print(f"hands23: {len(failures)} frames returned no output", set(failures))


if __name__ == "__main__":
    main()
