# Kaggle CPU kernel avito-io: how fast can the compact splits (kernel-output inputs) be read and copied to the
# local disk? The T4 speed test was bound by reading chunks through mmap from /kaggle/input (~20 MB/s).
set -x
df -h /tmp /kaggle/working
SRC=data/compact
time cat $SRC/train_000_063/emb.npy > /dev/null
mkdir -p /tmp/compact
time cp -rL $SRC/train_064_127 /tmp/compact/
time (for c in train_128_191 train_192_255 train_256_319 train_320_383; do cp -rL $SRC/$c /tmp/compact/ & done; wait)
df -h /tmp
du -sh /tmp/compact
time cat /tmp/compact/train_064_127/emb.npy > /dev/null
python - <<'PY'
import time, numpy as np
t = time.time(); a = np.load("data/compact/train_448_511/cand_f.npy", mmap_mode="r"); b = np.array(a)
print(f"mmap np.array of {b.nbytes / 1e9:.2f} GB from input: {b.nbytes / 1e6 / (time.time() - t):.0f} MB/s", flush=True)
PY
