#!/usr/bin/env python3
"""Collect the licence files of every Rust crate built into the programs.

A zip of LITE contains code from many open-source crates. Their licences ask
that the licence text and copyright notices travel with the programs. This
script copies those files out of the crates' own source folders, exactly as
their authors wrote them, and writes an index.

It follows normal dependencies only: build tools and test helpers do not end
up in the programs, so they are left out.

Usage:  python scripts/collect-licenses.py <rust target> <output folder>
        python scripts/collect-licenses.py x86_64-pc-windows-msvc dist/licenses

Only the Python standard library and `cargo metadata` are used.
"""

import json
import pathlib
import re
import shutil
import subprocess
import sys

LICENCE_FILE = re.compile(r"^(licen[cs]e|copying|copyright|notice|unlicense|patents)", re.IGNORECASE)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    target, out = sys.argv[1], pathlib.Path(sys.argv[2])

    metadata = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", target]
        )
    )
    packages = {p["id"]: p for p in metadata["packages"]}
    nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
    ours = set(metadata["workspace_members"])

    # Everything reachable from our own crates through normal dependencies.
    linked, todo = set(), list(ours)
    while todo:
        package_id = todo.pop()
        if package_id in linked:
            continue
        linked.add(package_id)
        for dep in nodes[package_id]["deps"]:
            if any(kind["kind"] is None for kind in dep["dep_kinds"]):
                todo.append(dep["pkg"])

    third_party = sorted(
        (packages[i] for i in linked - ours), key=lambda p: (p["name"].lower(), p["version"])
    )

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    index = [
        "Rust crates built into LITE Captions",
        "",
        "Each crate's own licence files are in the folder named after it.",
        "",
    ]
    missing = []
    for package in third_party:
        label = f"{package['name']}-{package['version']}"
        source = pathlib.Path(package["manifest_path"]).parent
        files = sorted(f for f in source.iterdir() if f.is_file() and LICENCE_FILE.match(f.name))
        licence = package.get("license") or f"see {package.get('license_file') or 'the crate'}"
        index.append(f"{label}")
        index.append(f"    licence: {licence}")
        if package.get("repository"):
            index.append(f"    source:  {package['repository']}")
        if files:
            folder = out / label
            folder.mkdir()
            for file in files:
                shutil.copyfile(file, folder / file.name)
        else:
            missing.append(label)
            index.append("    (the crate ships no licence file; the licence named above applies)")
    (out / "INDEX.txt").write_text("\n".join(index) + "\n", encoding="utf-8")

    print(f"{len(third_party)} crates, {len(missing)} without a licence file of their own", file=sys.stderr)
    for label in missing:
        print(f"  no licence file: {label}", file=sys.stderr)


if __name__ == "__main__":
    main()
