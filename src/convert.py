"""VISOR -> COCO with the official VISOR-HOS script (it also applies the documented annotation fixes).

  val   : hos (hands + contacted objects, side/contact/offset) and active (all active objects).
  train : hos, then images and boxes resized to the EPIC frame size used throughout the study.
"""
import shutil
import sys

from PIL import Image

from common import COCO, EPIC_SIZE, RESULTS, TOOLS, VISOR, WORK, load_json, save_json, scale_coco, sh, visor_items


def official(mode, split, unzip):
    flags = "--unzip_img --copy_img" if unzip else "--copy_img"
    sh(f"python gen_coco_format.py --epick_visor_store={VISOR} --mode={mode} --split {split} {flags}",
       cwd=TOOLS / "VISOR-HOS" / "data_preparation")


def val():
    official("hos", "val", unzip=True)
    official("active", "val", unzip=False)
    total = sum(len(visor_items(load_json(p))) for p in (VISOR / "annotations" / "val").glob("*.json"))
    kept = len(load_json(COCO / "epick_visor_coco_hos" / "annotations" / "val.json")["images"])
    save_json({"annotated_frames": total, "kept": kept, "excluded_inconclusive": total - kept},
              RESULTS / "conversion_val.json")
    print(f"val: {kept} of {total} annotated frames kept, {total - kept} excluded (inconclusive relations)")
    shutil.rmtree(VISOR / "rgb_frames" / "val")
    shutil.rmtree(COCO / "epick_visor_coco_active" / "val")  # identical copies of the hos images


def train():
    official("hos", "train", unzip=True)
    src = COCO / "epick_visor_coco_hos"
    out = WORK / "train"
    (out / "images").mkdir(parents=True, exist_ok=True)
    coco = load_json(src / "annotations" / "train.json")
    for im in coco["images"]:
        Image.open(src / "train" / im["file_name"]).resize(EPIC_SIZE, Image.BILINEAR).save(out / "images" / im["file_name"])
    save_json(scale_coco(coco, EPIC_SIZE), out / "train_hos.json")
    print(f"train: {len(coco['images'])} images, {len(coco['annotations'])} annotations at {EPIC_SIZE}")
    shutil.rmtree(src / "train")
    shutil.rmtree(VISOR / "rgb_frames" / "train")


if __name__ == "__main__":
    {"val": val, "train": train}[sys.argv[1]]()
