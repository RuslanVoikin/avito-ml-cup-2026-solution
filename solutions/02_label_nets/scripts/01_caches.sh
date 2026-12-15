#!/bin/bash
# Step 1: feature caches from the raw data (CPU + a little GPU; ~1.5 h, ~45 GB in $AVITO_CACHE, peak RAM ~45 GB).
# The order matters: collab3 / itemnb / stats read the base arrays of train M and train L, so every prepare runs first.
source "$(dirname "$0")/common.sh"
prep() { $PY -c "
import sys, train_nn
split, size = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
d = train_nn.prepare(split, size); print(split, size, len(d['offsets']) - 1, 'feeds', flush=True)" "$@"; }
step validation $PY -c "import validation; validation.prepare()"      # val labels, scored feeds, 5 user folds
step prep-val prep val
step prep-test prep test
step prep-L prep train L
step prep-M prep train M
COLLAB_WORKERS=${COLLAB_WORKERS:-4} step collab3 $PY collab.py --target val --target test --target train:L      # collaborative votes of similar users
step itemnb $PY embedding_neighbours.py items --target val --target test --target train:L                     # nearest items by embedding (GPU)
step stats $PY item_stats.py --size L                                                                          # item popularity statistics
step future $PY future_f5.py --size L                                                                          # f5 of the same item in other feeds
step futurep $PY future_pseudo.py --size L                                                                     # variant p of the above
step fviews $PY future_views.py --target val --target test --target train:L                                   # later views by other users (blend step 3)
echo CACHES_DONE
