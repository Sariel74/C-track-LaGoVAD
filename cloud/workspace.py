"""Resolve the independent author checkout and verify immutable cloud inputs."""
from hashlib import file_digest
import os
from pathlib import Path
import subprocess

CLOUD_DIR = Path(__file__).resolve().parent
COMPETITION_ROOT = CLOUD_DIR.parent
AUTHOR_COMMIT = "e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b"
ROOT = Path(os.environ.get("LAGOVAD_OFFICIAL_ROOT", COMPETITION_ROOT.with_name(
    "LaGoVAD-official-reproduction"))).expanduser().resolve()


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_author():
    if ROOT == COMPETITION_ROOT or COMPETITION_ROOT in ROOT.parents:
        raise RuntimeError("Use an independent author checkout outside the competition repository")
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    if head != AUTHOR_COMMIT:
        raise RuntimeError(f"Expected author commit {AUTHOR_COMMIT}, found {head}")
    subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--"], check=True)
    return head


def verify_weights():
    for line in (CLOUD_DIR / "weights.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        if sha256(ROOT / name) != digest:
            raise RuntimeError(f"Weight/config hash mismatch: {ROOT / name}")
