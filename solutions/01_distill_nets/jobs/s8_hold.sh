# Keep scripts/idle_stop.sh from stopping the box before the final local backup (the local night finalizer destroys the
# instance after an md5-checked backup): hold until runs/RELEASE exists or HOLD_UNTIL (epoch seconds) has passed.
until [ -f runs/RELEASE ] || [ "$(date +%s)" -ge "${HOLD_UNTIL:?}" ]; do sleep 60; done
