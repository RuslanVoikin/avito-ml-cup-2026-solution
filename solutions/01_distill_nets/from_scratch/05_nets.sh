#!/bin/bash
# Step 5: 24 base networks, 12 epochs each (about 8 hours per network on an RTX 4090 with two networks on the card).
source "$(dirname "$0")/common.sh"
lanes train_net $(nets base)
