from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
ALLOWED_TOP_LEVEL = {"ASSET_MANIFEST.sha256", "ASSET_VERSION.json", "data", "models", "results"}
ASSET_VERSION = "FLAIR-v7-ET-trial52"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Install and verify the FLAIR v7 ET runtime assets.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file-id", help="Public Google Drive file ID.")
    source.add_argument("--archive", type=Path, help="Path to a local runtime ZIP.")
    parser.add_argument("--sha256", required=True, help="Expected SHA-256 of the ZIP archive.")
    parser.add_argument("--keep-archive", action="store_true")
    return parser.parse_args()


def safe_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = archive.infolist()
    for member in members:
        path = Path(member.filename)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe ZIP member: {member.filename}")
        if path.parts and path.parts[0] not in ALLOWED_TOP_LEVEL:
            raise ValueError(f"Unexpected ZIP member: {member.filename}")
    return members


def verify_manifest() -> None:
    manifest = ROOT / "ASSET_MANIFEST.sha256"
    if not manifest.exists():
        raise FileNotFoundError("ASSET_MANIFEST.sha256 is missing after extraction")
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        expected, relative = line.split(None, 1)
        relative = relative.removeprefix("*").removeprefix("./")
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing runtime asset: {relative}")
        actual = sha256(path)
        if actual.lower() != expected.lower():
            raise ValueError(f"Runtime asset SHA-256 mismatch: {relative}")


def download_archive(file_id: str) -> Path:
    import gdown

    archive_path = ROOT / "flair_colab_assets.zip"
    partial_path = archive_path.with_suffix(archive_path.suffix + ".part")
    for path in (archive_path, partial_path):
        if path.exists():
            path.unlink()

    print("Downloading versioned runtime assets...")
    result = gdown.download(id=file_id, output=str(archive_path), quiet=False)
    if not result or not archive_path.is_file():
        raise RuntimeError("Google Drive asset download failed")
    return archive_path


def main() -> None:
    args = parse_args()
    archive_path = args.archive.expanduser() if args.archive else download_archive(args.file_id)
    actual_archive_sha = sha256(archive_path)
    if actual_archive_sha.lower() != args.sha256.lower():
        raise ValueError(
            f"Archive SHA-256 mismatch: expected {args.sha256}, got {actual_archive_sha}"
        )

    with zipfile.ZipFile(archive_path) as archive:
        members = safe_members(archive)
        version = json.loads(archive.read("ASSET_VERSION.json")).get("version")
        if version != ASSET_VERSION:
            raise ValueError(f"Expected runtime assets {ASSET_VERSION}, got {version!r}")
        bad_file = archive.testzip()
        if bad_file is not None:
            raise ValueError(f"ZIP CRC failure: {bad_file}")
        archive.extractall(ROOT, members=members)

    verify_manifest()
    print("Runtime assets verified:", version)
    if args.file_id and not args.keep_archive:
        archive_path.unlink()


if __name__ == "__main__":
    main()
