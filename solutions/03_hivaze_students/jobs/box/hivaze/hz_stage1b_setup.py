"""hivaze stage 1b setup (26.11 ~22:50 MSK): recipes for the popularity-light students of both
variants (the authors' insurance against private staleness: 8 popularity inputs out, one clipped exposure count in).
Writes (idempotent):
  configs/recipes/model_popularity_light_noenc.toml       popularity_light without the 6 trajectory-encoder inputs (pre2_*) = 21 inputs
  configs/recipes/model_popularity_light_noenc_f5n.toml   + our 19 f5n inputs (clip_10) = 40 inputs
  configs/recipes/student_popularity_light_noenc_hzasis.toml      model popularity_light_noenc, teacher hz_asis
  configs/recipes/student_popularity_light_noenc_f5n_hzf5n.toml   model popularity_light_noenc_f5n, teacher hz_f5n
"""
import re
from pathlib import Path

RC = Path("/workspace/hivaze/configs/recipes")
NCOL = 19

src = (RC / "model_popularity_light.toml").read_text()
lines = src.splitlines(keepends=True)
kept = [line for line in lines if 'file = "pre2_' not in line]
assert len(lines) - len(kept) == 6, f"expected 6 encoder inputs, removed {len(lines) - len(kept)}"
noenc = ("# PATCH (our box, 26.11): popularity_light WITHOUT the six trajectory-encoder inputs (pre2_*) — 21 pre-computed inputs.\n"
         + "".join(kept))
(RC / "model_popularity_light_noenc.toml").write_text(noenc)

start = noenc.index("inputs = [")
end = noenc.index("\n]", start)
add = ("\n  # PATCH (our box, 26.11): OUR f5 forward dynamics = the F5N family's 19 xfeat_f5n columns (train: test-faithful randomized\n"
       "  # pool; val / test: the split itself), raw values in [-1, 1.2].\n"
       + "".join(f'  {{ file = "f5n_{k:02d}", scaling = "clip_10" }},\n' for k in range(NCOL))).rstrip("\n")
f5n = ("# PATCH (our box, 26.11): popularity_light_noenc + 19 pre-computed inputs of OUR f5 forward dynamics (f5n_00 .. f5n_18).\n"
       + noenc[:end] + add + noenc[end:])
(RC / "model_popularity_light_noenc_f5n.toml").write_text(f5n)


def student(out, model, teacher):
    s = (RC / "student_popularity_light.toml").read_text()
    new = re.sub(r'^model = "popularity_light"', f'model = "{model}"', s, count=1, flags=re.M)
    new = re.sub(r'^teacher = "mean11"', f'teacher = "{teacher}"', new, count=1, flags=re.M)
    assert f'model = "{model}"' in new and f'teacher = "{teacher}"' in new, out
    (RC / out).write_text(f"# PATCH (our box, 26.11): student_popularity_light with model {model} and teacher {teacher}.\n" + new)


student("student_popularity_light_noenc_hzasis.toml", "popularity_light_noenc", "hz_asis")
student("student_popularity_light_noenc_f5n_hzf5n.toml", "popularity_light_noenc_f5n", "hz_f5n")
print("stage 1b recipes written")
