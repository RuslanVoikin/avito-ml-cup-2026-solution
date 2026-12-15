"""hivaze STAGE 1 setup (26.11 ~22:00 MSK): teacher recipes, [teachers] entries in configs/paths.toml and student recipes for
the two variants. Idempotent (paths entries are added once; recipes are rewritten with the given members).
    argv[1]: finished as-is teachers, comma list (e.g. hz_t951,hz_t952)
    argv[2]: finished f5n teachers, comma list, may be empty (e.g. hz_t951f,hz_t952f)
Writes: configs/recipes/teacher_hz_asis.toml (dump file teacher_hzA) + student_wide_noenc_hzasis.toml (model full_noenc, teacher hz_asis);
        with f5n teachers also teacher_hz_f5n.toml (teacher_hzF) + student_wide_noenc_f5n_hzf5n.toml (model full_noenc_f5n, teacher hz_f5n).
"""
import re
import sys
from pathlib import Path

HZ = Path("/workspace/hivaze")
RC, PATHS = HZ / "configs/recipes", HZ / "configs/paths.toml"
asis = [m for m in sys.argv[1].split(",") if m]
f5n = [m for m in (sys.argv[2] if len(sys.argv) > 2 else "").split(",") if m]
assert asis, "no as-is teacher"


def teacher_recipe(name, dump_file, members):
    listed = ", ".join(f'"{m}"' for m in members)
    (RC / f"teacher_{name}.toml").write_text(
        f"# PATCH (our box, 26.11): per-feed-centred mean of our hivaze teachers {', '.join(members)}.\n\n"
        f'name = "{name}"\n\n[[dumps]]\nfile = "{dump_file}"\nmembers = [{listed}]\n')


def student_recipe(out, model, teacher):
    src = (RC / "student_wide_noenc.toml").read_text()
    new = re.sub(r'^model = "full_noenc"', f'model = "{model}"', src, count=1, flags=re.M)
    new = re.sub(r'^teacher = "mean11"', f'teacher = "{teacher}"', new, count=1, flags=re.M)
    assert f'model = "{model}"' in new and f'teacher = "{teacher}"' in new, out
    (RC / out).write_text(f"# PATCH (our box, 26.11): student_wide_noenc with model {model} and teacher {teacher}.\n" + new)


paths = PATHS.read_text()
add = [f'{name} = "artifacts/teachers/teacher_{name}.npy"   # PATCH (our box, 26.11): our hivaze teachers'
       for name in ["hz_asis"] + (["hz_f5n"] if f5n else []) if not re.search(rf"^{name} = ", paths, flags=re.M)]
if add:
    anchor = re.search(r"^mean25 = .*$", paths, flags=re.M)
    assert anchor, "no mean25 entry in [teachers]"
    PATHS.write_text(paths[:anchor.end()] + "\n" + "\n".join(add) + paths[anchor.end():])
teacher_recipe("hz_asis", "teacher_hzA", asis)
student_recipe("student_wide_noenc_hzasis.toml", "full_noenc", "hz_asis")
if f5n:
    teacher_recipe("hz_f5n", "teacher_hzF", f5n)
    student_recipe("student_wide_noenc_f5n_hzf5n.toml", "full_noenc_f5n", "hz_f5n")
print("setup OK: as is", asis, "| f5n", f5n or "none")
