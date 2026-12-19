"""Download both pinned upstream checkpoints, checking LFS SHA256 or git blob IDs."""

import concurrent.futures
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
ROOT.mkdir(exist_ok=True, parents=True)
jobs = []
for kind, rev in [
    ("INT4", "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"),
    ("INT4-assistant", "1966a87abdb368b106ae19d1382667ecf6d0b928"),
]:
    slug = "meta-models/Muse-Glimmer-1.5-30B-" + kind
    manifest = ROOT / (kind + ".json")
    if not manifest.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "-o",
                str(manifest),
                f"https://huggingface.co/api/models/{slug}/revision/{rev}?blobs=true",
            ],
            check=True,
        )
    data = json.loads(manifest.read_text())
    if data["sha"] != rev or data["id"] != slug:
        raise ValueError("unexpected model revision")
    (ROOT / kind).mkdir(exist_ok=True)
    for file in data["siblings"]:
        name = file["rfilename"]
        if Path(name).name != name or name in ("..", "."):
            raise ValueError(name)
        jobs.append(
            (file, ROOT / kind / name, f"https://huggingface.co/{slug}/resolve/{rev}/{name}")
        )


def download(job):
    file, dst, url = job
    tmp = dst if dst.is_file() else dst.with_name(dst.name + ".part")
    if not tmp.exists() or tmp.stat().st_size < file["size"]:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--retry",
                "4",
                "--speed-limit",
                "30000",
                "--speed-time",
                "60",
                "-C",
                "-",
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
    if "lfs" in file:
        with tmp.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        expected = file["lfs"]["sha256"]
    else:
        digest = hashlib.sha1(f"blob {file['size']}\0".encode() + tmp.read_bytes()).hexdigest()
        expected = file["blobId"]
    if digest != expected or tmp.stat().st_size != file["size"]:
        raise ValueError("bad file " + str(tmp))
    if tmp != dst:
        tmp.rename(dst)
    print(dst.name, digest, flush=True)


with concurrent.futures.ThreadPoolExecutor(6) as pool:
    list(pool.map(download, sorted(jobs, key=lambda j: -j[0]["size"])))
