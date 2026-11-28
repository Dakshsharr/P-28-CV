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

## Third-party code and data

- EPIC-KITCHENS VISOR annotations and EPIC-KITCHENS-100 frames (non-commercial licence).
- [VISOR-HOS](https://github.com/epic-kitchens/VISOR-HOS): COCO conversion script and PointRend weights, used unchanged.
- [epic-kitchens-download-scripts](https://github.com/epic-kitchens/epic-kitchens-download-scripts).
- 100DOH hand–object detector, Shan et al. CVPR 2020.
