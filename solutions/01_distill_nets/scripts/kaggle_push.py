"""Run a job script on Kaggle as a private script kernel (free CPU, or GPU T4 x2 with --gpu).

    python -I scripts/kaggle_push.py --name avito-prep-a --job jobs/kaggle/prep_a.sh
    python -I scripts/kaggle_push.py --name avito-k01 --job jobs/kaggle/k01.sh --gpu \
        --source avito-prep-a --source avito-prep-b --source avito-prep-c

The code (src/avito, scripts, jobs/kaggle) travels inside the kernel as a base64 tar.gz and is unpacked to
/tmp/avito, so it is not part of the output. There data/competition links to the raw competition data
(a Kaggle dataset with the competition data, KAGGLE_DATASET=owner/name) and data/compact/<split> to every compact split found in the
outputs of the --source kernels. The job runs with bash from /tmp/avito; whatever it writes to
/kaggle/working is the kernel's output (at most ~20 GB), fetched with `kaggle kernels output`.
"""

import os
import base64
import io
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

import click

ROOT = Path(__file__).resolve().parents[1]
DATASET = os.environ.get("KAGGLE_DATASET", "")  # owner/name of a Kaggle dataset with the competition data
KAGGLE = ["uvx", "--quiet", "--from", "kaggle>=1.8", "--with", "six", "kaggle"]

RUNNER = r'''
import base64, glob, io, os, subprocess, sys, tarfile
from pathlib import Path

CODE = "@CODE@"
JOB = "@JOB@"

root = Path("/tmp/avito")
root.mkdir(parents=True, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:gz").extractall(root)
compact = root / "data" / "compact"
compact.mkdir(parents=True, exist_ok=True)
for success in glob.glob("/kaggle/input/**/train/impressions/_SUCCESS", recursive=True):
    raw = Path(success).parents[2]
    (root / "data" / "competition").symlink_to(raw)
    (root / "sample_submission.parquet").symlink_to(raw / "sample_submission.parquet")
    print("raw data:", raw, flush=True)
    break
for config in sorted(glob.glob("/kaggle/input/**/*__run.json", recursive=True)):  # run dirs from --dataset uploads
    run = Path(config).name.split("__")[0]
    target = root / "runs" / run
    if not target.exists():
        target.mkdir(parents=True)
        for file in glob.glob(str(Path(config).parent / f"{run}__*")):
            (target / Path(file).name.split("__", 1)[1]).symlink_to(file)
        print("run:", target, sorted(os.listdir(target)), flush=True)
for meta in sorted(glob.glob("/kaggle/input/**/meta.json", recursive=True)):
    split = Path(meta).parent
    if (split.name in ("val", "test") or split.name.startswith("train_")) and not (compact / split.name).exists():
        (compact / split.name).symlink_to(split)
        print("compact split:", split, flush=True)

print(sys.version, flush=True)
subprocess.run("nproc; free -g; df -h /kaggle/working /tmp; nvidia-smi || true", shell=True)
missing = []
for name in ("numpy", "polars", "pyarrow", "numba", "click", "torch"):
    try:
        print(name, __import__(name).__version__, flush=True)
    except Exception as error:
        print(name, "MISSING", error, flush=True)
        missing.append(name)
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
env = dict(os.environ, PYTHONPATH=str(root / "src"), OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
sys.exit(subprocess.run(["bash", JOB], cwd=root, env=env).returncode)
'''


def pack() -> str:
    """src/avito, scripts and jobs/kaggle as a base64 tar.gz."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for part in ("src/avito", "scripts", "jobs/kaggle"):
            tar.add(ROOT / part, arcname=part, filter=lambda info: None if "__pycache__" in info.name else info)
    return base64.b64encode(buffer.getvalue()).decode()


def kaggle_user() -> str:
    view = subprocess.run([*KAGGLE, "config", "view"], capture_output=True, text=True, check=True).stdout
    return next(line.split(":", 1)[1].strip() for line in view.splitlines() if line.strip().startswith("- username"))


@click.command()
@click.option("--name", required=True, help="kernel slug, also its title (lowercase letters, digits, dashes)")
@click.option("--job", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="bash script under jobs/kaggle/")
@click.option("--gpu/--cpu", default=False, show_default=True, help="GPU T4 x2 (uses the weekly GPU quota)")
@click.option("--source", "sources", multiple=True, help="slug of a kernel of this account whose output is used")
@click.option("--dataset", "datasets", multiple=True,
              help="slug of a private dataset of this account (scripts/kaggle_dataset.py: run dirs -> runs/<name>)")
@click.option("--dry-run", is_flag=True, help="write the kernel folder to ./kaggle-kernel instead of pushing")
def main(name: str, job: Path, gpu: bool, sources: tuple[str, ...], datasets: tuple[str, ...], dry_run: bool):
    job = job.resolve().relative_to(ROOT)
    if job.parts[:2] != ("jobs", "kaggle"):
        raise click.ClickException("the job must be under jobs/kaggle/ (only that part of jobs/ is packed)")
    user = kaggle_user()
    metadata = {
        "id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": gpu, "enable_internet": True, "dataset_sources": [DATASET, *(d if "/" in d else f"{user}/{d}" for d in datasets)],
        "kernel_sources": [f"{user}/{source}" for source in sources], "competition_sources": [],
    }
    runner = RUNNER.replace("@CODE@", pack()).replace("@JOB@", job.as_posix())
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path("kaggle-kernel") if dry_run else Path(tmp)
        folder.mkdir(exist_ok=True)
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (folder / "run.py").write_text(runner)
        if dry_run:
            print(f"kernel folder written to {folder}/ ({len(runner) // 1024} KB run.py)")
            return
        command = [*KAGGLE, "kernels", "push", "-p", str(folder)]
        if gpu:
            command += ["--accelerator", "NvidiaTeslaT4"]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
