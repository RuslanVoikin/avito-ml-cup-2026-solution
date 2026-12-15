# Session 7: keep the idle watchdog off until runs/RELEASE appears (at most 6 h), so phase 2 can be launched by hand
# after phase 1 and the backup done before the instance is destroyed.
for _ in $(seq 1 360); do
    if [ -f runs/RELEASE ]; then break; fi
    sleep 60
done
echo S7HOLD_RELEASED
