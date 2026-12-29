"""Verify release files and restore selected archives into the checkout."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
packages = json.loads((root / "artifacts/manifest.json").read_text(encoding="utf8"))["packages"]
folder = Path(sys.argv[1] if len(sys.argv) > 1 else "downloads")
done = 0
for name, spec in packages.items():
    path = folder / name
    if not path.is_file():
        continue
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise SystemExit(f"Bad archive checksum: {path}")
    with zipfile.ZipFile(path) as archive:
        for key, item in spec["files"].items():
            target = root / key
            if root not in target.resolve().parents:
                raise SystemExit(f"Unsafe path: {key}")
            data = archive.read(key)
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise SystemExit(f"Bad checksum: {key}")
            if target.exists():
                if target.read_bytes() != data:
                    raise SystemExit(f"Refusing to overwrite {key}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as f:
                    f.write(data)
    done += 1
    print("Verified", name)
if not done:
    raise SystemExit("No matching release archives found")
print("Restored", done, "of", len(packages), "archives")
