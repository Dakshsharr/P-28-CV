#!/usr/bin/env bash
# Regenerates every result from a clean checkout.  Usage: bash run_all.sh [data|traindata|all]
set -euo pipefail
cd "$(dirname "$0")/src"
stage="${1:-all}"

if [[ "$stage" == data || "$stage" == all ]]; then
  python download.py val      # VISOR cohort, frame mapping, EPIC rgb_frames + released 100DOH detections
  python convert.py val       # official VISOR-HOS COCO conversion
  python sweep.py             # exposure sweep N = 1, 3, 5, 9, 15  (Eq. 1)
  python stats.py             # blur index + hand motion per exposure, benchmark audit (O6)
  python controls.py          # Gate 1 checks
fi

if [[ "$stage" == traindata || "$stage" == all ]]; then
  python download.py train    # VISOR train subset for family (c), participants disjoint from the cohort
  python convert.py train
fi
