"""Adapt github.com/hivaze/avito-personal-ranking-2026 (MIT, commit aeb69b7) to our box (2 x RTX 4090, 24 GB each, 341 GB RAM).
26.11.

1. avito_ranker/data/loader.py — HOST-INPUTS mode (env AVITO_HOST_INPUTS=1; default unchanged): the two biggest train arrays — the view's
   inputs (float16, 15.6 GiB) and f1..f5 (float32, 4.6 GiB) — stay in host RAM; gather() computes the candidate rows of a batch on the
   CPU with the same formula as on the GPU (no device sync), takes those rows on the host (≈ 3 MB per batch) and ships them with a
   non-blocking copy. GPU memory of the train split 36.8 -> ≈ 16.6 GiB (load peak 52.5 GiB -> ≈ 17 GiB), values bit-identical.
2. configs/recipes/model_full_noenc.toml — the full view without the six trajectory-encoder inputs (pre2_*): the encoder needs a
   79 GB corpus and ten GPU models (their own measured cost of dropping it: about −0.0008 per member).
3. configs/recipes/teacher_hard_label_noenc.toml / student_wide_noenc.toml — the same recipes on model "full_noenc".
    cd /workspace/hivaze && .venv/bin/python /workspace/agents/main/hivaze/patch_hivaze.py
"""
import re
from pathlib import Path

ROOT = Path("/workspace/hivaze")


def patch(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"anchor found {text.count(old)}x: {old[:80]!r}")
    return text.replace(old, new)


loader = ROOT / "avito_ranker/data/loader.py"
t = loader.read_text()
if "AVITO_HOST_INPUTS" not in t:
    t = patch(t, "from collections.abc import Sequence\n", "import os\nfrom collections.abc import Sequence\n")
    t = patch(t, "    finetune_extras: Tensor | None = None  # float32 [n_candidates, n_extras], see attach_finetune_extras\n",
              "    finetune_extras: Tensor | None = None  # float32 [n_candidates, n_extras], see attach_finetune_extras\n"
              "    host_inputs: bool = False  # patch (our box): inputs and f1..f5 live in host RAM, rows shipped per batch\n")
    t = patch(t, "        user_embedding = self.user_embedding[feed].float()\n",
              "        user_embedding = self.user_embedding[feed].float()\n"
              "        row_host = None\n"
              "        if self.host_inputs:  # the same rows as `row`, computed on the CPU (no device sync)\n"
              "            sizes_host = self.feed_sizes[feed_ids][:, None]\n"
              "            first_host = self.candidate_offsets[feed_ids][:, None]\n"
              "            slot_host = np.arange(width)[None, :]\n"
              "            row_host = torch.from_numpy(np.where(slot_host < sizes_host, first_host + slot_host, first_host))\n")
    t = patch(t, "            candidate_numeric=self.candidate_numeric[row],\n",
              "            candidate_numeric=self._take(self.candidate_numeric, row, row_host),\n")
    t = patch(t, "            inputs=self.inputs[row].float(),\n", "            inputs=self._take(self.inputs, row, row_host).float(),\n")
    t = patch(t, "    def scatter(self, flat_scores: Tensor, batch: Batch, scores: Tensor) -> None:\n",
              "    def _take(self, table: Tensor, row: Tensor, row_host: Tensor | None) -> Tensor:\n"
              "        \"\"\"table[row] on the device; in host-inputs mode the table is on the host and only the batch rows are shipped.\"\"\"\n"
              "        if row_host is None:\n"
              "            return table[row]\n"
              "        part = table[row_host]\n"
              "        if self.device.type == 'cuda':\n"
              "            part = part.pin_memory()\n"
              "        return part.to(self.device, non_blocking=True)\n\n"
              "    def scatter(self, flat_scores: Tensor, batch: Batch, scores: Tensor) -> None:\n")
    t = patch(t, "def _inputs_on_device(split: str, view: InputView, device: torch.device) -> Tensor:\n",
              "def _inputs_on_host(split: str, view: InputView) -> Tensor:\n"
              "    \"\"\"Host-RAM twin of _inputs_on_device (patch): the same float16 values, stacked on the CPU.\"\"\"\n"
              "    columns = [torch.from_numpy(column.scale(load_input(split, column.file, mmap=False))).to(torch.float16)\n"
              "               for column in view.columns]\n"
              "    return torch.stack(columns, 1)\n\n\n"
              "def _inputs_on_device(split: str, view: InputView, device: torch.device) -> Tensor:\n")
    t = patch(t, "        candidate_numeric=torch.stack([on_device(flat(f\"cand_f{k}\")) for k in range(1, 6)], dim=1),\n",
              "        candidate_numeric=(torch.stack([torch.from_numpy(np.ascontiguousarray(flat(f\"cand_f{k}\"))) for k in range(1, 6)], dim=1)\n"
              "                           if host else torch.stack([on_device(flat(f\"cand_f{k}\")) for k in range(1, 6)], dim=1)),\n")
    t = patch(t, "        inputs=_inputs_on_device(split, view, device),\n    )\n",
              "        inputs=_inputs_on_host(split, view) if host else _inputs_on_device(split, view, device),\n        host_inputs=host,\n    )\n")
    t = patch(t, "    device = torch.device(device)\n    feeds = read_feeds(split)\n",
              "    device = torch.device(device)\n    host = os.environ.get(\"AVITO_HOST_INPUTS\", \"0\") == \"1\"\n    feeds = read_feeds(split)\n")
    loader.write_text(t)
    print("loader.py patched")
else:
    print("loader.py already patched")

rec = ROOT / "configs/recipes"
full = (rec / "model_full.toml").read_text()
noenc = re.sub(r"\n  # Scores of the self-supervised trajectory encoder:.*?\n(  \{ file = \"pre2_[^\n]*\n)+", "\n", full, flags=re.S)
assert "pre2_" not in noenc and noenc.count("{ file =") == 28, noenc.count("{ file =")
noenc = noenc.replace("# Ranker of the full view: 34 pre-computed inputs",
                      "# PATCH (our box): the full view WITHOUT the six trajectory-encoder inputs (pre2_*) — 28 pre-computed inputs.\n"
                      "# Ranker of the full view: 34 pre-computed inputs", 1)
(rec / "model_full_noenc.toml").write_text(noenc)
for name in ("teacher_hard_label", "student_wide"):
    src = (rec / f"{name}.toml").read_text()
    out = re.sub(r'^model = "full"', 'model = "full_noenc"', src, count=1, flags=re.M)
    assert out != src, name
    (rec / f"{name}_noenc.toml").write_text("# PATCH (our box): model full_noenc (no trajectory-encoder inputs).\n" + out)
print("recipes written: model_full_noenc, teacher_hard_label_noenc, student_wide_noenc")
