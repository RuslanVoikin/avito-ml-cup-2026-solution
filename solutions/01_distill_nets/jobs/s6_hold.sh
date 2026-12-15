# Session 6: after both slots end, keep the idle watchdog off until runs/RELEASE (at most 30 min: tight budget).
until grep -q "^NN30_DONE" runs/s6_a-job.log 2>/dev/null && grep -q "^NN31_DONE" runs/s6_b-job.log 2>/dev/null; do sleep 60; done
echo S6_QUEUES_DONE
for _ in $(seq 1 30); do
    if [ -f runs/RELEASE ]; then break; fi
    sleep 60
done
echo S6HOLD_RELEASED
