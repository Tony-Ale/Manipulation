"""Restore the pinned G1 hand model, its meshes, and its upstream documentation."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import urllib.request
import xml.etree.ElementTree as ET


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
    checksums = {entry["path"]: entry["sha"] for entry in tree["tree"]
                 if entry["type"] == "blob" and entry["path"].startswith("unitree_g1/")}

    def fetch(name: str) -> Path:
        remote_path = f"unitree_g1/{name}"
        expected = checksums[remote_path]
        path = DESTINATION / remote_path
        payload = path.read_bytes() if path.exists() else read_url(
            f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{remote_path}"
        )
        # Git hashes include a blob header; verify cached and downloaded assets alike.
        digest = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        if digest != expected:
            raise RuntimeError(f"Asset checksum mismatch: {remote_path}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        return path

    model = ET.parse(fetch("g1_with_hands.xml"))
    mesh_dir = model.find("compiler").attrib["meshdir"]
    files = {f"{mesh_dir}/{mesh.attrib['file']}" for mesh in model.findall("asset/mesh")}
    files.update(("LICENSE", "README.md", "CHANGELOG.md"))
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, sorted(files)))
    print(f"Verified {1 + len(files)} G1 files at revision {REVISION}.")


if __name__ == "__main__":
    main()
