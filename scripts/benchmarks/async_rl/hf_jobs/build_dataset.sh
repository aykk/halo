#!/usr/bin/env bash
# runs inside a cpu job on the halo image: builds the code-contests pools with halo's own preparation script at
# the base commit and pushes them as public configs of one dataset repo.
# launch: hf jobs run --flavor cpu-xl --secrets HF_TOKEN -e REPO=<user>/<dataset> <halo image> -- bash <this file>
set -euo pipefail

BASE_COMMIT=db5cca3f2f529557a50dc9c76d116469dfbbdb32
REPO=${REPO:?hub dataset repo to push to}

git clone --quiet https://github.com/whitecircle/halo.git /tmp/halo
cd /tmp/halo
git checkout --quiet "$BASE_COMMIT"
export PYTHONPATH=/tmp/halo

# r1500-2600 is the pool halo's docs build for its curriculum; r800-1400 gives a small model problems it can attempt
for band in "800 1400" "1500 2600"; do
  set -- $band
  echo "DATASET_BUILD band r$1-$2"
  python scripts/environments/preparation/prepare_code_dataset.py \
    --adapter codeforces --dataset open-r1/codeforces --config verifiable \
    --min_rating "$1" --max_rating "$2" --config_name "r$1-$2" \
    --push_to_hub "$REPO" --no-private
done
echo "DATASET_DONE $REPO"
