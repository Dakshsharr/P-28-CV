#!/usr/bin/env bash
# Regenerates every result from a clean checkout.  Usage: bash run_all.sh [data|traindata|gpu|train|report|all]
set -euo pipefail
cd "$(dirname "$0")/src"
stage="${1:-all}"
work="${P28_WORK:-/kaggle/working}"

find_data() {   # on Kaggle, prepared data arrives as the data notebook's output
  if [[ -z "${P28_DATA:-}" && ! -d "$work/sweep" ]]; then
    export P28_DATA="$(dirname "$(dirname "$(find /kaggle/input -path '*/sweep/val_hos.json' | head -1)")")"
  fi
  echo "data from: ${P28_DATA:-$work}"
}

gather_predictions() {   # predictions made in earlier runs, attached as inputs
  mkdir -p "$work/predictions"
  for d in $(find /kaggle/input -type d -path '*/predictions/*' -not -path '*/predictions/*/*' 2>/dev/null); do
    [[ -d "$work/predictions/$(basename "$d")" ]] || cp -r "$d" "$work/predictions/"
  done
}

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

if [[ "$stage" == gpu || "$stage" == all ]]; then
  find_data
  gather_predictions          # exposures already predicted in an earlier run are skipped
  log="$work/logs"; mkdir -p "$log"
  (CUDA_VISIBLE_DEVICES=0 python infer_visorhos.py hos && CUDA_VISIBLE_DEVICES=0 python infer_visorhos.py active) \
      > "$log/visorhos.log" 2>&1 &                     # family (b), GPU 0
  CUDA_VISIBLE_DEVICES=1 python infer_hands23.py > "$log/hands23.log" 2>&1 &  # family (a), GPU 1
  wait
  tail -n 5 "$log/visorhos.log" "$log/hands23.log" || true
  python evaluate.py
fi

if [[ "$stage" == train || "$stage" == all ]]; then
  find_data
  python train_frcnn.py train   # family (c)
  python train_frcnn.py infer
  gather_predictions
  python evaluate.py
fi

if [[ "$stage" == report || "$stage" == all ]]; then
  find_data
  gather_predictions
  [[ -f "$work/results/metrics.csv" ]] || python evaluate.py
  python figures.py
  python demo.py visorhos P07_103 15
fi
