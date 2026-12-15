"""Reproducibility record of a run (30.11).

capture() is called when a run starts and keeps everything in memory, so later edits of the code during a long run do not
leak into the record; write() puts it next to the run's results:

    runs/<name>/repro.json     command line, launcher script, versions, GPU, environment, hashes of the code and inputs
    runs/<name>/code.tar.gz    every *.py of the project root and the launching queue script, as they were at the start

To repeat a run: unpack code.tar.gz into an empty folder next to the data, check the input hashes in repro.json, run the
recorded argv. Training on the GPU is not bitwise deterministic (no CUDA determinism), so a repeat agrees in the metric
within seed-like noise, while scoring an existing model.pt is exact.
"""

import hashlib
import io
import json
import os
import platform
import socket
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MD5_LIMIT = 2 * 1024**3  # files up to 2 GB get an md5 (teacher, checkpoints); larger ones only size and mtime
ENV_PREFIXES = ("PYTORCH_", "AVITO_", "CUDA_", "TE_", "COLLAB_", "OMP_", "MKL_")


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(path) -> dict:
    path = Path(path)
    if not path.exists():
        return {"missing": True}
    stat = path.stat()
    out = {"bytes": stat.st_size, "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime))}
    if path.is_file() and stat.st_size <= MD5_LIMIT:
        out["md5"] = md5_of(path)
    return out


def folder_listing(folder) -> dict:
    """Size and mtime of every file of a cache folder (too large to hash at every start; a rebuilt file changes both)."""
    folder = Path(folder)
    if not folder.is_dir():
        return {"missing": True}
    return {item.name: [item.stat().st_size, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(item.stat().st_mtime))]
            for item in sorted(folder.iterdir()) if item.is_file()}


def launcher() -> Path | None:
    """The queue script that started this process (the parent shell's .sh argument), if any."""
    try:
        parts = Path(f"/proc/{os.getppid()}/cmdline").read_bytes().split(b"\0")
        parent_cwd = Path(os.readlink(f"/proc/{os.getppid()}/cwd"))
    except OSError:
        return None
    for part in parts[1:]:
        candidate = Path(part.decode(errors="replace"))
        if candidate.suffix == ".sh":
            candidate = candidate if candidate.is_absolute() else parent_cwd / candidate
            if candidate.is_file():
                return candidate
    return None


def capture(inputs=(), folders=()) -> dict:
    """inputs: files the run reads (hashed up to MD5_LIMIT); folders: cache folders (listed)."""
    blobs = {path.name: path.read_bytes() for path in sorted(ROOT.glob("*.py"))}
    script = launcher()
    if script is not None:
        blobs[f"launcher/{script.name}"] = script.read_bytes()
    code = hashlib.sha256()
    for name in sorted(blobs):
        code.update(name.encode() + b"\0" + blobs[name] + b"\0")
    record = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "argv": [sys.executable, *sys.argv],
        "cwd": os.getcwd(),
        "host": socket.gethostname(),
        "launcher": str(script) if script else None,
        "code_sha256": code.hexdigest(),
        "files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(blobs.items())},
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "env": {key: value for key, value in sorted(os.environ.items()) if key.startswith(ENV_PREFIXES)},
    }
    try:
        import numpy, polars, torch
        record["versions"] = {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                              "numpy": numpy.__version__, "polars": polars.__version__}
        if torch.cuda.is_available():
            record["gpu"] = torch.cuda.get_device_name(0)
    except Exception as error:  # the record must never stop a run
        record["versions_error"] = repr(error)
    record["inputs"] = {str(path): describe(path) for path in inputs if path}
    record["folders"] = {str(folder): folder_listing(folder) for folder in folders if folder}
    return {"record": record, "blobs": blobs}


def write(folder, captured: dict, **extra) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    record = {**captured["record"], "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z"), **extra}
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, data in sorted(captured["blobs"].items()):
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), int(time.time())
            archive.addfile(info, io.BytesIO(data))
    for target, data in (("code.tar.gz", buffer.getvalue()), ("repro.json", (json.dumps(record, indent=1) + "\n").encode())):
        partial = folder / f"{target}.partial"
        partial.write_bytes(data)
        partial.replace(folder / target)
