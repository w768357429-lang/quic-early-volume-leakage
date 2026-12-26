#!/usr/bin/env python3
"""Unpack all shipped trace archives (data/**/traces.tar.gz) across platforms.

Finds both data/<dataset>/traces.tar.gz and data/netem/<group>/traces.tar.gz
recursively, and extracts each into its parent directory so that traces land in
<parent>/traces/<flow_id>.jsonl.

Usage:
    python code/unpack_traces.py            # skip directories already unpacked
    python code/unpack_traces.py --force    # re-extract every archive
"""
import argparse
import os
import tarfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def already_unpacked(parent):
    tdir = os.path.join(parent, "traces")
    if not os.path.isdir(tdir):
        return False
    return any(fn.endswith(".jsonl") for fn in os.listdir(tdir))


def safe_extractall(tf, dest):
    try:
        tf.extractall(dest, filter="data")
    except TypeError:
        # Python < 3.11.4 without the filter keyword
        tf.extractall(dest)


def main():
    ap = argparse.ArgumentParser(description="Unpack data/**/traces.tar.gz trace archives")
    ap.add_argument("--root", default=os.path.join(REPO, "data"),
                    help="Directory to search recursively (default: <repo>/data)")
    ap.add_argument("--force", action="store_true",
                    help="Re-extract even if <dir>/traces/ already contains .jsonl files")
    args = ap.parse_args()

    archives = []
    for dirpath, _, filenames in os.walk(args.root):
        for fn in sorted(filenames):
            if fn == "traces.tar.gz":
                archives.append(os.path.join(dirpath, fn))
    archives.sort()

    extracted, skipped = 0, 0
    t0 = time.time()
    for arc in archives:
        parent = os.path.dirname(arc)
        rel = os.path.relpath(arc, args.root)
        if already_unpacked(parent) and not args.force:
            skipped += 1
            print(f"[skip] {rel} (traces/ already present)")
            continue
        with tarfile.open(arc, "r:gz") as tf:
            safe_extractall(tf, parent)
        extracted += 1
        print(f"[ok]   {rel} -> {os.path.join(os.path.relpath(parent, args.root), 'traces')}")

    print(f"\nDone: {extracted} extracted, {skipped} skipped ({time.time() - t0:.1f}s).")


if __name__ == "__main__":
    main()
