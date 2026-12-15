#!/bin/bash
# Step 4: 5 fold models: the AXD recipe + the val labels of 4 of the 5 user folds in training (weight 20), fold k held out (~20 h).
source "$(dirname "$0")/common.sh"
train_model nn-L-kdaxdvf0-s32 "$AXD --val-fold 0 --val-weight 20" 32
train_model nn-L-kdaxdvf1-s32 "$AXD --val-fold 1 --val-weight 20" 32
for k in 2 3 4; do train_model srv-L-kdaxdvf$k-s32 "$AXD --val-fold $k --val-weight 20" 32; done
echo FOLDS_DONE
