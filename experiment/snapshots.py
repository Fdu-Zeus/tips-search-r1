"""Verify each published stage or materialize one in a fresh directory. No training."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / "history"
RECORDS = json.loads((HISTORY / "sources.json").read_bytes())


def verified(file, expected):
    payload = file.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {file}")
    return payload


def entries(stage):
    data = verified(HISTORY / f"{stage}.sha256", RECORDS[stage]["manifest_sha256"])
    result = {}
    for row in data.decode().splitlines():
        digest, path = row.split("  ", 1)
        if Path(path).is_absolute() or ".." in Path(path).parts or path in result:
            raise ValueError(f"Invalid path: {path}")
        result[path] = digest
    return result


def verify(base, stage, strict=False):
    files = entries(stage)
    if strict and {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()} != files.keys():
        raise ValueError("Unexpected file list")
    for p, expected in files.items():
        data = verified(base / p, expected)
        if p.endswith(".py"):
            compile(data, p, "exec")
    print(f"{stage}: {len(files)} sources verified")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", choices=tuple(RECORDS))
    p.add_argument("--to", type=Path, help="New, non-existing destination directory")
    args = p.parse_args()
    if bool(args.extract) != bool(args.to):
        p.error("--extract and --to go together")
    verify(ROOT, "1005")
    for stage in ("100", "600"):
        entries(stage)
        verified(HISTORY / f"{stage}.patch", RECORDS[stage]["patch_sha256"])
    print("Both historical patches and manifests verified")
    if args.extract is None:
        return
    patch = shutil.which("git")
    if args.extract != "1005" and not patch:
        p.error("Install Git to materialize a historical stage")
    out = args.to.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name in entries("1005"):
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    if args.extract != "1005":
        with (HISTORY / f"{args.extract}.patch").open("rb") as edits:
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            env["GIT_CEILING_DIRECTORIES"] = str(out.parent)
            subprocess.run([patch, "-c", "core.autocrlf=false", "apply", "--no-index",
                            "--whitespace=nowarn", "-p1"],
                           cwd=out, env=env, stdin=edits, check=True)
    verify(out, args.extract, strict=True)


if __name__ == "__main__":
    main()
