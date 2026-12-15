"""Upload run dirs (model.pt + run.json) as a private Kaggle dataset for `kaggle_push.py --dataset SLUG`.

    python -I scripts/kaggle_dataset.py --slug avito-teachers --run runs/remote/nn-55 --run runs/remote/nn-56

Files are stored flat as <run>__model.pt / <run>__run.json (the kernel runner rebuilds runs/<run>/ from them).
Creates the dataset (private) or adds a new version if it already exists.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import click

KAGGLE = ["uvx", "--quiet", "--from", "kaggle>=1.8", "--with", "six", "kaggle"]


@click.command()
@click.option("--slug", required=True, help="dataset slug (lowercase letters, digits, dashes)")
@click.option("--run", "runs", multiple=True, required=True, type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--message", default="update", show_default=True)
def main(slug: str, runs: tuple[Path, ...], message: str):
    view = subprocess.run([*KAGGLE, "config", "view"], capture_output=True, text=True, check=True).stdout
    user = next(line.split(":", 1)[1].strip() for line in view.splitlines() if line.strip().startswith("- username"))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for run in runs:
            for name in ("model.pt", "run.json"):
                shutil.copy(run / name, folder / f"{run.name}__{name}")
        (folder / "dataset-metadata.json").write_text(json.dumps(
            {"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=2) + "\n")
        exists = subprocess.run([*KAGGLE, "datasets", "status", f"{user}/{slug}"], capture_output=True, text=True).returncode == 0
        command = ([*KAGGLE, "datasets", "version", "-p", str(folder), "-m", message] if exists
                   else [*KAGGLE, "datasets", "create", "-p", str(folder)])
        print(" ".join(command[len(KAGGLE):]), [p.name for p in sorted(folder.iterdir())], flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
