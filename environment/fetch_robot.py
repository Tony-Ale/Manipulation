"""Download only the pinned G1 model, meshes, and license from MuJoCo Menagerie."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
REVISION = "0059d4335f8156206f63a35662313385f7ad6d74"
REPOSITORY = "google-deepmind/mujoco_menagerie"
DESTINATION = ROOT / "assets" / "menagerie"


def read_url(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "oog-humanoid"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def main() -> None:
    tree = json.loads(read_url(
        f"https://api.github.com/repos/{REPOSITORY}/git/trees/{REVISION}?recursive=1"
    ))
    if tree.get("truncated"):
        raise RuntimeError("Incomplete repository tree; refusing a partial model download.")
    entries = [entry for entry in tree["tree"] if entry["type"] == "blob"
               and entry["path"].startswith("unitree_g1/")
               and (entry["path"].endswith((".xml", ".STL", ".stl", ".md"))
                    or entry["path"].endswith("/LICENSE"))]

    def fetch(entry: dict) -> None:
        path = DESTINATION / entry["path"]
        payload = path.read_bytes() if path.exists() else read_url(
            f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{entry['path']}"
        )
        # Git hashes include a blob header; verify cached and downloaded assets alike.
        digest = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        if digest != entry["sha"]:
            raise RuntimeError(f"Asset checksum mismatch: {entry['path']}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, entries))
    print(f"Verified {len(entries)} G1 files at revision {REVISION}.")


if __name__ == "__main__":
    main()
