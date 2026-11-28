"""Download data.

  val   : VISOR annotations + frames for the cohort, VISOR->EPIC frame mapping,
          EPIC-KITCHENS-100 rgb_frames and released 100DOH hand-object detections.
  train : a VISOR train subset (~5k frames, participants disjoint from the cohort) for family (c).
"""
import shutil
import subprocess
import sys
from collections import defaultdict

import pandas as pd

from common import EPIC, TOOLS, VISOR, VISOR_URL, WORK, cohort, load_json, sh, visor_items

VISOR_VAL = """P01_107 P02_02 P02_09 P02_12 P03_10 P03_120 P03_14 P03_22 P04_06 P04_13 P04_24 P06_03 P06_05
P06_10 P06_106 P06_108 P07_101 P07_103 P07_110 P08_17 P09_02 P09_07 P09_103 P09_104 P09_106 P12_04 P18_01
P18_02 P21_01 P22_107 P24_09 P25_09 P25_101 P26_01 P26_02 P26_108 P27_105 P28_05 P29_04 P30_07 P30_110
P32_07 P37_102""".split()


def fetch(url, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    sh(f"wget -q -nc -P {dst_dir} {url}")


def visor_json(split, vid):
    fetch(f"{VISOR_URL}/GroundTruth-SparseAnnotations/annotations/{split}/{vid}.json", VISOR / "annotations" / split)
    return VISOR / "annotations" / split / f"{vid}.json"


def visor_frames(split, vid):
    fetch(f"{VISOR_URL}/GroundTruth-SparseAnnotations/rgb_frames/{split}/{vid[:3]}/{vid}.zip",
          VISOR / "rgb_frames" / split / vid[:3])


def clone(repo):
    path = TOOLS / repo.split("/")[1]
    if not path.exists():
        sh(f"git clone -q https://github.com/{repo} {path}")
    return path


def video_info():
    return pd.read_csv(clone("epic-kitchens/epic-kitchens-100-annotations") / "EPIC_100_video_info.csv",
                       index_col="video_id")


def select_cohort(n=12):
    """50 fps val videos only (keeps exposure times exact); one per participant first, shortest first."""
    info = video_info().loc[VISOR_VAL]
    info = info[info["fps"].round() == 50].sort_values("duration")
    first = info.groupby(info.index.str[:3]).head(1)
    return sorted(pd.concat([first, info.drop(first.index)]).head(n).index)


def val():
    videos = cohort()
    assert select_cohort() == videos, "cohort.txt differs from the selection rule"
    downloader = clone("epic-kitchens/epic-kitchens-download-scripts")
    with open(WORK / "epic_download.log", "w") as log:
        epic = subprocess.Popen([sys.executable, "epic_downloader.py", "--rgb-frames", "--masks",
                                 "--specific-videos", ",".join(videos), "--output-path", str(EPIC)],
                                cwd=downloader, stdout=log, stderr=subprocess.STDOUT)
        for v in videos:
            visor_json("val", v)
            visor_frames("val", v)
        fetch(f"{VISOR_URL}/frame_mapping.json", WORK)
        clone("epic-kitchens/VISOR-HOS")
        epic.wait()

    root = EPIC / "EPIC-KITCHENS"
    missing = [v for v in videos if not (root / v[:3] / "rgb_frames" / f"{v}.tar").exists()]
    if missing:
        raise SystemExit(f"EPIC rgb_frames missing for {missing}; see {WORK / 'epic_download.log'}")
    out = WORK / "epic_hand_objects"
    out.mkdir(exist_ok=True)
    for v in videos:
        pkl = root / v[:3] / "hand-objects" / f"{v}.pkl"
        if pkl.exists():
            shutil.copy(pkl, out)
        else:
            print("no released hand-object detections for", v)


def train_candidates():
    held_out = {v[:3] for v in cohort()}
    ids = [v for v in video_info().index if v[:3] not in held_out]
    found = []
    for v in ids:
        url = f"{VISOR_URL}/GroundTruth-SparseAnnotations/annotations/train/{v}.json"
        if subprocess.run(["wget", "-q", "--spider", url]).returncode == 0:
            found.append(v)
    return found


def train(target=5000):
    """Round-robin over participants until ~target annotated frames; only those videos are kept."""
    clone("epic-kitchens/VISOR-HOS")
    counts = {v: len(visor_items(load_json(visor_json("train", v)))) for v in train_candidates()}
    by_participant = defaultdict(list)
    for v in sorted(counts, key=counts.get):
        by_participant[v[:3]].append(v)
    chosen, total = [], 0
    while total < target and any(by_participant.values()):
        for p in sorted(by_participant):
            if by_participant[p] and total < target:
                v = by_participant[p].pop()
                chosen.append(v)
                total += counts[v]
    for v in counts:
        if v not in chosen:
            (VISOR / "annotations" / "train" / f"{v}.json").unlink()
    for v in chosen:
        visor_frames("train", v)
    (WORK / "train_videos.txt").write_text("\n".join(sorted(chosen)) + "\n")
    print(f"train subset: {len(chosen)} videos, {total} annotated frames, "
          f"{len({v[:3] for v in chosen})} participants")


if __name__ == "__main__":
    {"val": val, "train": train}[sys.argv[1]]()
