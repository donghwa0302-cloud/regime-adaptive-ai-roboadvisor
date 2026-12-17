from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent

def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(4 * 1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()

def main():

    manifest_path = ROOT / "project_manifest.json"
    master_path = ROOT / "checkpoints/master_checkpoint.json"

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    with master_path.open("r", encoding="utf-8") as f:
        master = json.load(f)

    if sha256(manifest_path) != master["manifest_sha256"]:

        print("FAIL: Manifest hash mismatch.")
        return 1

    failed = []
    passed = 0

    for record in manifest["files"]:

        relative = record["relative_path"]
        path = ROOT / relative

        if not path.is_file():

            failed.append((relative, "MISSING"))
            continue

        if path.stat().st_size != record["size_bytes"]:

            failed.append((relative, "SIZE MISMATCH"))
            continue

        if sha256(path) != record["sha256"]:

            failed.append((relative, "HASH MISMATCH"))
            continue

        passed += 1

    total = len(manifest["files"])

    print("=" * 70)
    print("PROJECT TRANSFER VERIFICATION")
    print("=" * 70)
    print("Project root:", ROOT)
    print(f"Verified files: {passed}/{total}")
    print("Failed files:", len(failed))

    for relative, reason in failed:

        print(reason, "|", relative)

    if failed:

        print("TRANSFER VERIFICATION FAILED")
        return 1

    print("TRANSFER VERIFICATION PASSED")
    return 0

if __name__ == "__main__":

    sys.exit(main())
