#!/bin/bash
# Step 3: the 9 students of the honest part (no val labels in training), each trunk -> branch -> fine-tune on val (~33 h).
source "$(dirname "$0")/common.sh"
for s in 31 33; do train_model nn-L-kdp-s$s "$KDP" $s; finetune nn-L-kdp-s$s; done
for s in 32 34; do train_model srv-L-kdaux-s$s "$AUX" $s; finetune srv-L-kdaux-s$s; done
train_model nn-L-kddnx-s32 "$DNX" 32; finetune nn-L-kddnx-s32
train_model srv-L-kddnx-s34 "$DNX" 34; finetune srv-L-kddnx-s34
train_model srv-L-kdaxd-s32 "$AXD" 32; finetune srv-L-kdaxd-s32
train_model nn-L-kdaxd-s34 "$AXD" 34; finetune nn-L-kdaxd-s34
train_model srv-L-kdaxd-s36 "$AXD" 36; finetune srv-L-kdaxd-s36
echo STUDENTS_DONE
