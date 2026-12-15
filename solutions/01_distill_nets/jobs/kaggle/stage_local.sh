# Source this from a Kaggle job: copy the compact splits (kernel-output inputs = network mounts, ~20 MB/s when read
# through mmap chunk by chunk) to the local disk once, in parallel, and point data/compact/<split> at the copies.
mkdir -p /tmp/local
started=$(date +%s)
for split in data/compact/*; do cp -rL "$split" /tmp/local/ & done
wait
for split in /tmp/local/*; do ln -sfn "$split" "data/compact/$(basename "$split")"; done
echo "staged $(du -sh /tmp/local | cut -f1) in $(( $(date +%s) - started )) s"
