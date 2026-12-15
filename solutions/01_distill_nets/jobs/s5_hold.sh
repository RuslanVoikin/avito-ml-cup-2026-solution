# Session 5: keeps the idle watchdog off after both queues end until runs/RELEASE appears (at most 2 h),
# so the backup can be done by hand before the instance is destroyed.
until grep -q "^NN24_DONE" runs/s5_a-job.log 2>/dev/null && grep -q "^NN25_DONE" runs/s5_b-job.log 2>/dev/null; do
    sleep 60
done
echo S5_QUEUES_DONE
for _ in $(seq 1 120); do
    if [ -f runs/RELEASE ]; then break; fi
    sleep 60
done
echo S5HOLD_RELEASED
