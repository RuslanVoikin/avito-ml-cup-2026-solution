#!/bin/bash
# Step 6: 36 polished networks: 2 more epochs from the last snapshot of a base network, without dropout and history masking (about an hour each).
source "$(dirname "$0")/common.sh"
lanes train_net $(nets polish)
