# Session 7: extends s7_hold.sh (6 h from boot) — keeps the idle watchdog off until runs/RELEASE appears, at most
# 10 h from its start, so the backup can run after the last phase-2 training ends.
for _ in $(seq 1 600); do
    if [ -f runs/RELEASE ]; then break; fi
    sleep 60
done
echo S7HOLD2_RELEASED
