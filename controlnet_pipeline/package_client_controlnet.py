import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-name", required=True)
    parser.add_argument("--controlnet-dir", required=True)
    parser.add_argument("--upload-root", required=True)
    args = parser.parse_args()

    source = Path(args.controlnet_dir)
    if not source.exists():
        raise FileNotFoundError(source)

    target = Path(args.upload_root) / args.client_name / "controlnet"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)

    files = []
    for path in sorted(target.rglob("*")):
        if path.is_file():
            files.append({
                "path": path.relative_to(target).as_posix(),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            })

    manifest = {
        "client_name": args.client_name,
        "artifact": "controlnet",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": files,
    }
    manifest_path = target.parent / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Packaged ControlNet adapter at {target}")
    print(f"Wrote manifest at {manifest_path}")


if __name__ == "__main__":
    main()
