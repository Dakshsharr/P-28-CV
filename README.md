# Blur-Anchored Validation of Egocentric Hand–Object Interaction Detection

UCS532 sessional project P28. Does the detector that wins on VISOR AP still find the hand when it moves?

Each VISOR-annotated frame is re-rendered at five exposures by averaging N consecutive 50 fps
EPIC-KITCHENS frames centred on it (N = 1, 3, 5, 9, 15 → 20–300 ms), with the annotation held fixed.
Three detector families are scored at every exposure on hand box, active-object box and contact state.

## Run

```bash
pip install -r requirements.txt
bash run_all.sh data        # CPU: download, convert, sweep, stats, Gate 1 checks
bash run_all.sh traindata   # CPU: VISOR train subset for family (c)
bash run_all.sh gpu         # GPU: families (a) and (b) at every exposure, then evaluation
bash run_all.sh train       # GPU: family (c) fine-tuning + inference, then evaluation of all three
bash run_all.sh report      # figures, main table and the demo video
```

Paths are set by environment variables: `P28_WORK` (outputs, default `/kaggle/working`),
`P28_DATA` (prepared data, defaults to `P28_WORK`), `P28_EPIC` (EPIC tar files, default `/tmp/ek`).

## Code

| File | Purpose | Proposal |
|---|---|---|
| `cohort.txt` | 12 VISOR val videos, 11 participants, 50 fps | Sec 4 |
| `src/download.py` | VISOR, frame mapping, EPIC rgb_frames, released 100DOH detections; train subset | Sec 4 |
| `src/convert.py` | official VISOR-HOS COCO conversion | Sec 4 |
| `src/sweep.py` | exposure sweep, Eq. (1) | Sec 5.3 |
| `src/stats.py` | blur index (Laplacian, Tenengrad), hand motion per window, benchmark audit | Sec 5.3, 6.1, O6 |
| `src/metrics.py` | COCO AP, hand matching, contact accuracy, H+ / H−, false-positive rate | Sec 6.1 |
| `src/controls.py` | Gate 1 checks | Sec 6.4, Gate 1 |
| `src/inference.py` | runs a detector on every swept frame at every exposure | Sec 5.3 |
| `src/infer_hands23.py` | family (a): Hands23, the proposal's fallback (100DOH weights are no longer downloadable) | Sec 5.2, risks |
| `src/infer_100doh.py` | family (a) as proposed: 100DOH + Gate 1 comparison with EPIC's released detections; kept for when the weights are available | Sec 5.2 |
| `src/infer_visorhos.py` | family (b): VISOR-HOS PointRend (hos and active models) | Sec 5.2 |
| `src/evaluate.py` | metrics per method and exposure, video bootstrap CIs, rank analysis, detector controls | Sec 6.1–6.2 |
| `src/train_frcnn.py` | family (c): Faster R-CNN fine-tuned at 640 px; side and contact folded into the class | Sec 5.2 |
| `src/figures.py` | report figures and main table, O4 strata, O6 audit, failure gallery | Sec 7 |
| `src/demo.py` | demo video: live overlays on the same clip at 20 ms and 180 ms | deliverable |

## Third-party code and data

- EPIC-KITCHENS VISOR annotations and EPIC-KITCHENS-100 frames (non-commercial licence).
- [VISOR-HOS](https://github.com/epic-kitchens/VISOR-HOS): COCO conversion script and PointRend weights, used unchanged.
- [epic-kitchens-download-scripts](https://github.com/epic-kitchens/epic-kitchens-download-scripts).
- [Hands23 detector](https://github.com/EvaCheng-cty/hands23_detector), Cheng et al. NeurIPS 2023, released weights.
- 100DOH hand–object detector, Shan et al. CVPR 2020. Run through the pure-PyTorch port
  [hand_object_detector_pytorch](https://github.com/larsrpe/hand_object_detector_pytorch) (same weights), with a
  one-line fix to its `detect()` return value; the released code's CUDA ops do not build on current PyTorch.
- [epic-kitchens-100-hand-object-bboxes](https://github.com/epic-kitchens/epic-kitchens-100-hand-object-bboxes) to read the released detections.
