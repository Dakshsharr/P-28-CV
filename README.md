# Blur-Anchored Validation of Egocentric Hand–Object Interaction Detection

UCS532 Open Challenge, problem **P28 — Egocentric Hand-Object Interaction**.
Does the detector that wins on VISOR AP still find the hand when it moves?

## Problem

Detect hands, the objects they touch and the contact state in egocentric kitchen video (EPIC-KITCHENS VISOR), and
analyse motion-blur failures. Detectors are normally ranked by AP on VISOR's sparse annotated frames, which tend to be
sharp. We make motion blur a controlled variable: every annotated frame is re-rendered at five exposures by averaging
N = 1, 3, 5, 9, 15 consecutive 50 fps EPIC-KITCHENS-100 frames centred on it (20–300 ms), with the annotation held fixed,
and three detector families are scored at every exposure on hand AP, active-object AP, contact accuracy, and phantom (H+)
and missed (H−) contact.

## Data (not in this repo; downloaded by the scripts)

| Data | Link | Subset used |
|---|---|---|
| EPIC-KITCHENS VISOR sparse annotations + frames | https://epic-kitchens.github.io/VISOR/ (data: https://data.bris.ac.uk/data/dataset/2v6cgv1x04ol22qp9rm9x2j6a7) | 12 val videos in `cohort.txt` (11 participants, all 50 fps) for evaluation; 14 train videos from 14 participants disjoint from the cohort (`train_videos.txt`, 5,075 frames) for family (c) |
| VISOR → EPIC frame mapping | `frame_mapping.json` from the VISOR release | cohort videos |
| EPIC-KITCHENS-100 rgb_frames (456×256) | https://github.com/epic-kitchens/epic-kitchens-download-scripts | the 12 cohort videos |

Evaluation set: 1,981 frames (355 of 2,336 annotated frames excluded for inconclusive hand relations, as in VISOR's own
evaluation) plus 165 no-hand frames, each at 5 exposures.

## Run

```bash
pip install -r requirements.txt
bash run_all.sh all          # everything below, in order
# or stage by stage:
bash run_all.sh data        # CPU: download, convert, sweep, blur/motion stats, Gate 1 checks
bash run_all.sh traindata   # CPU: VISOR train subset for family (c)
bash run_all.sh gpu         # GPU: families (a) and (b) at every exposure, then evaluation
bash run_all.sh train       # GPU: family (c) fine-tuning + inference, then evaluation of all methods
bash run_all.sh report      # figures, tables (incl. LaTeX) and the demo video
```

The main table is `results/table_main.md` (also `results/latex/table_main.tex`). Paths are set by environment variables:
`P28_WORK` (outputs, default `/kaggle/working`), `P28_DATA` (prepared data, defaults to `P28_WORK`), `P28_EPIC` (EPIC tar
files, default `/tmp/ek`). On Kaggle each stage was run as a separate notebook, with earlier stages' outputs attached as
inputs; `run_all.sh` finds them automatically.

## Hardware and runtime

Kaggle notebooks. CPU stages: Kaggle CPU session (4 vCPU). GPU stages: 2 × NVIDIA Tesla T4 (16 GB), PyTorch 2.11 /
CUDA 13.0, Detectron2 built from source (≈3 min).

| Stage | Hardware | Wall time |
|---|---|---|
| data | CPU | ≈3 h, mostly the ≈6 GB EPIC download |
| traindata | CPU | ≈20 min |
| gpu: VISOR-HOS on 2,146 frames × 5 exposures | 1 × T4 | ≈60 min per model |
| gpu: Hands23 | 1 × T4 | see `logs/hands23.log` |
| train: Faster R-CNN, 4,000 iterations | 1 × T4 | see the training log |
| report | 1 × T4 | ≈30 min |

## Seeds

All randomness is seeded: Faster R-CNN training `cfg.SEED = 0` (printed in the Detectron2 config at the start of the
training log); video-level bootstrap resamples use seeds `0 … 99` (`P28_BOOT`); stream-frame sampling in `stats.py` and
the join check in `controls.py` use seed 0; figure sampling uses seed 0.

## Results

See `results/` (figures, tables, logs). Main table (hand AP@0.5 and contact accuracy, 95% video-bootstrap CI):

| method | exposure | hand_AP50 | obj_AP50 | contact_acc | match_rate | phantom_contact_H+ | missed_contact_H- | side_acc | nohand_FP | hand AP % of N=1 | contact acc % of N=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Faster R-CNN (ours) | 20 ms | 0.962 [0.94, 0.98] | 0.477 [0.44, 0.52] | 0.951 [0.94, 0.96] | 0.962 [0.94, 0.98] | 0.564 [0.41, 0.65] | 0.015 [0.01, 0.02] | 0.988 [0.98, 0.99] | 0.097 | 100% | 100% |
| Faster R-CNN (ours) | 60 ms | 0.953 [0.93, 0.97] | 0.450 [0.40, 0.49] | 0.946 [0.93, 0.96] | 0.953 [0.93, 0.97] | 0.630 [0.50, 0.72] | 0.017 [0.01, 0.03] | 0.984 [0.98, 0.99] | 0.164 | 99% | 100% |
| Faster R-CNN (ours) | 100 ms | 0.928 [0.89, 0.95] | 0.402 [0.35, 0.45] | 0.950 [0.94, 0.96] | 0.922 [0.89, 0.95] | 0.635 [0.55, 0.72] | 0.015 [0.01, 0.02] | 0.987 [0.98, 0.99] | 0.152 | 96% | 100% |
| Faster R-CNN (ours) | 180 ms | 0.873 [0.82, 0.92] | 0.344 [0.29, 0.39] | 0.950 [0.94, 0.96] | 0.862 [0.81, 0.91] | 0.627 [0.52, 0.71] | 0.023 [0.02, 0.03] | 0.987 [0.98, 0.99] | 0.158 | 91% | 100% |
| Faster R-CNN (ours) | 300 ms | 0.808 [0.74, 0.87] | 0.279 [0.22, 0.32] | 0.941 [0.92, 0.96] | 0.794 [0.73, 0.86] | 0.700 [0.59, 0.78] | 0.031 [0.02, 0.04] | 0.985 [0.98, 0.99] | 0.139 | 84% | 99% |
| VISOR-HOS | 20 ms | 0.969 [0.96, 0.98] | 0.452 [0.38, 0.53] | 0.961 [0.95, 0.97] | 0.967 [0.95, 0.98] | 0.160 [0.11, 0.21] | 0.031 [0.02, 0.04] | 0.991 [0.98, 1.00] | 0.073 | 100% | 100% |
| VISOR-HOS | 60 ms | 0.949 [0.94, 0.97] | 0.408 [0.34, 0.48] | 0.943 [0.93, 0.95] | 0.949 [0.93, 0.97] | 0.298 [0.26, 0.35] | 0.042 [0.03, 0.05] | 0.992 [0.99, 1.00] | 0.097 | 98% | 98% |
| VISOR-HOS | 100 ms | 0.917 [0.89, 0.95] | 0.370 [0.30, 0.43] | 0.930 [0.91, 0.94] | 0.915 [0.88, 0.94] | 0.384 [0.34, 0.43] | 0.052 [0.04, 0.07] | 0.988 [0.98, 0.99] | 0.103 | 95% | 97% |
| VISOR-HOS | 180 ms | 0.846 [0.80, 0.89] | 0.291 [0.22, 0.37] | 0.920 [0.91, 0.93] | 0.833 [0.78, 0.88] | 0.420 [0.35, 0.51] | 0.064 [0.06, 0.08] | 0.990 [0.98, 1.00] | 0.085 | 87% | 96% |
| VISOR-HOS | 300 ms | 0.766 [0.70, 0.82] | 0.241 [0.17, 0.31] | 0.915 [0.89, 0.94] | 0.749 [0.67, 0.82] | 0.453 [0.36, 0.58] | 0.068 [0.05, 0.09] | 0.990 [0.98, 1.00] | 0.073 | 79% | 95% |

Families completed: VISOR-HOS (b) and our Faster R-CNN (c). Family (a) was not completed: the 100DOH weights are no longer
downloadable, and the Hands23 fallback (`src/infer_hands23.py`) did not finish before the deadline. Spearman ρ between the
benchmark ranking (hand AP at 20 ms) and the ranking at each blurred exposure is −1 for both hand AP and contact accuracy
(`results/rank.csv`). Bootstrap CIs use 50 video-level resamples (`P28_BOOT=50`).

Gate 1: N = 1 frames bit-identical to the released frames (1,981/1,981); VISOR→EPIC frame join correct (300/300);
blur index monotonic in N (hand-crop Laplacian variance 574 → 74). VISOR-annotated frames are sharper than the frames
of the same videos (median Laplacian variance 633 vs 517).

## Code

| File | Purpose | Proposal |
|---|---|---|
| `cohort.txt` | 12 VISOR val videos, 11 participants, 50 fps | Sec 4 |
| `src/download.py` | VISOR, frame mapping, EPIC rgb_frames, released hand-object detections; train subset | Sec 4 |
| `src/convert.py` | official VISOR-HOS COCO conversion | Sec 4 |
| `src/sweep.py` | exposure sweep, Eq. (1) | Sec 5.3 |
| `src/stats.py` | blur index (Laplacian, Tenengrad), hand motion per window, benchmark audit | Sec 5.3, 6.1, O6 |
| `src/metrics.py` | COCO AP, hand matching, contact accuracy, H+ / H−, false-positive rate | Sec 6.1 |
| `src/controls.py` | Gate 1 checks | Sec 6.4 |
| `src/inference.py` | runs a detector on every swept frame at every exposure | Sec 5.3 |
| `src/infer_hands23.py` | family (a): Hands23, the pre-registered fallback (100DOH weights no longer downloadable) | Sec 5.2 |
| `src/infer_100doh.py` | family (a) as proposed (100DOH); kept for when the weights are available | Sec 5.2 |
| `src/infer_visorhos.py` | family (b): VISOR-HOS PointRend (hos and active models) | Sec 5.2 |
| `src/train_frcnn.py` | family (c): Faster R-CNN R50-FPN fine-tuned at 640 px; side and contact folded into the class | Sec 5.2 |
| `src/evaluate.py` | metrics per method and exposure, video bootstrap CIs, rank analysis (Arm C), detector controls | Sec 6 |
| `src/figures.py` | the six planned figures, main/rank/strata/control tables, LaTeX tables | Sec 8 |
| `src/demo.py` | demo video: live overlays on the same clip at 20 ms and 180 ms | deliverable |

What we implemented: the exposure sweep and its controls, the evaluation harness (matching, contact metrics, H+/H−,
bootstrap, rank analysis, strata), the blur/motion measurements and benchmark audit, family (c) training, figures and demo.
What we reused unchanged: the models and conversion code credited below.

## Credits (reused code, checkpoints and data)

- EPIC-KITCHENS VISOR (Darkhalil et al., NeurIPS 2022 D&B) and EPIC-KITCHENS-100 (Damen et al., IJCV 2022); non-commercial licence.
- [VISOR-HOS](https://github.com/epic-kitchens/VISOR-HOS): COCO conversion script, PointRend model code and released weights.
- [Hands23 detector](https://github.com/EvaCheng-cty/hands23_detector) (Cheng et al., NeurIPS 2023): code and released weights.
- [Detectron2](https://github.com/facebookresearch/detectron2) and its COCO-pretrained Faster R-CNN R50-FPN checkpoint.
- [epic-kitchens-download-scripts](https://github.com/epic-kitchens/epic-kitchens-download-scripts),
  [VISOR-FrameExtraction](https://github.com/epic-kitchens/VISOR-FrameExtraction),
  [epic-kitchens-100-annotations](https://github.com/epic-kitchens/epic-kitchens-100-annotations),
  [epic-kitchens-100-hand-object-bboxes](https://github.com/epic-kitchens/epic-kitchens-100-hand-object-bboxes).
- 100DOH (Shan et al., CVPR 2020) and its pure-PyTorch port
  [hand_object_detector_pytorch](https://github.com/larsrpe/hand_object_detector_pytorch) (used only by `infer_100doh.py`).

## AI-assistance declaration

An AI assistant (Claude, Anthropic) was used during this project: to help write and debug the pipeline code in `src/`
and `run_all.sh`, to diagnose errors on Kaggle, and to help draft the report and slides. The research question, objectives,
pre-registered hypotheses and evaluation design come from our proposal of 18 Oct. We ran every stage ourselves, checked the
outputs (including the Gate 1 controls), and every reported number comes from the logs and result files produced by this
repository. Both team members have read and can explain all of the code.
