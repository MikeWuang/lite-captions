#!/usr/bin/env python3
"""Download the prebuilt sherpa-onnx libraries and check them.

The engine worker links prebuilt native libraries. The sherpa-onnx crate can
download them by itself while it builds, but then nothing checks what came
down the wire. This script downloads the archive named in
packs/runtimes.json, compares its SHA-256 with the pinned value, and prints
the folder to pass to the build:

    SHERPA_ONNX_ARCHIVE_DIR=<printed folder> cargo build --release

Usage:  python scripts/fetch-runtime.py [linux-x64|windows-x64] [--dir FOLDER]

Only the Python standard library is used.
"""

import argparse
import hashlib
import json
import pathlib
import platform
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent


def default_platform() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if machine not in ("x86_64", "amd64"):
        sys.exit(f"no pinned libraries for this processor type: {machine}")
    if system == "windows":
        return "windows-x64"
    if system == "linux":
        return "linux-x64"
    sys.exit(f"no pinned libraries for this system: {system}")


def sha256_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("platform", nargs="?", default=None)
    parser.add_argument("--dir", default=str(ROOT / "target" / "runtime"))
    args = parser.parse_args()

    manifest = json.loads((ROOT / "packs" / "runtimes.json").read_text(encoding="utf-8"))
    runtime = next(r for r in manifest["runtimes"] if r["id"] == "sherpa-onnx")
    name = args.platform or default_platform()
    if name not in runtime["archives"]:
        sys.exit(f"unknown platform {name!r}; known: {', '.join(runtime['archives'])}")
    archive = runtime["archives"][name]

    folder = pathlib.Path(args.dir)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / archive["url"].rsplit("/", 1)[1]

    if not (target.is_file() and sha256_of(target) == archive["sha256"]):
        print(f"downloading {archive['url']}", file=sys.stderr)
        partial = target.with_name(target.name + ".part")
        with urllib.request.urlopen(archive["url"], timeout=120) as response, partial.open("wb") as out:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
        actual = sha256_of(partial)
        if actual != archive["sha256"]:
            partial.unlink()
            sys.exit(
                "the downloaded libraries do not match the pinned checksum\n"
                f"  expected {archive['sha256']}\n  got      {actual}"
            )
        partial.replace(target)

    print(f"sherpa-onnx {runtime['version']} for {name}: checksum is correct", file=sys.stderr)
    # The one line on stdout is the folder, for use in scripts.
    print(folder.resolve())


if __name__ == "__main__":
    main()
