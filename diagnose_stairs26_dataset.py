#!/usr/bin/env python3
"""Lightweight STAIRS26/DCASE2026 dataset diagnostics.

This script intentionally avoids loading the huge annotation JSON payloads.
It uses file names, frame-directory existence, and optional SQLite caches to
summarize the split/room/class skew that matters for SAI-SELD training.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import sqlite3
from collections import Counter, defaultdict


CLASS_NAMES = [
    "Female speech",
    "Male speech",
    "Clapping",
    "Telephone",
    "Laughter",
    "Domestic sounds",
    "Walk / footsteps",
    "Door open/close",
    "Music",
    "Musical instrument",
    "Water tap",
    "Bell",
    "Knock",
]


def json_to_seq_name(path: pathlib.Path) -> str:
    stem = path.stem
    return re.sub(r"_std$", "", stem, flags=re.IGNORECASE)


def room_id(seq_name: str) -> int | None:
    m = re.search(r"room(\d+)", seq_name)
    return int(m.group(1)) if m else None


def candidate_seq_dirs(frames_base: pathlib.Path, split_dir: str, seq_name: str) -> list[pathlib.Path]:
    return [
        frames_base / split_dir / seq_name,
        frames_base / split_dir / "3" / f"{seq_name}.mp4",
        frames_base / split_dir / "4" / f"{seq_name}.mp4",
        frames_base / split_dir / "6" / f"{seq_name}.mp4",
    ]


def existing_seq_dir(frames_base: pathlib.Path, split_dir: str, seq_name: str) -> pathlib.Path | None:
    for path in candidate_seq_dirs(frames_base, split_dir, seq_name):
        if path.is_dir():
            return path
    return None


def scan_label_splits(labels_base: pathlib.Path, frames_base: pathlib.Path) -> dict:
    split_counts = Counter()
    room_counts = defaultdict(Counter)
    missing = defaultdict(list)
    present = defaultdict(list)

    for split_path in sorted(p for p in labels_base.iterdir() if p.is_dir()):
        split = split_path.name
        for json_path in sorted(split_path.glob("*.json")):
            seq = json_to_seq_name(json_path)
            split_counts[split] += 1
            rid = room_id(seq)
            if rid is not None:
                room_counts[split][rid] += 1
            if existing_seq_dir(frames_base, split, seq) is None:
                missing[split].append(seq)
            else:
                present[split].append(seq)

    return {
        "split_counts": split_counts,
        "room_counts": room_counts,
        "missing": missing,
        "present": present,
    }


def db_summary(db_path: pathlib.Path) -> dict:
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    tables = {row[0] for row in cur.execute("select name from sqlite_master where type='table'")}
    out = {"path": db_path, "ok": {"seqs", "annots", "frame_classes"} <= tables}
    if not out["ok"]:
        con.close()
        return out

    out["seq_count"] = cur.execute("select count(*) from seqs").fetchone()[0]
    out["frame_count"] = cur.execute("select count(*) from annots").fetchone()[0]
    out["frame_class_pairs"] = cur.execute("select count(*) from frame_classes").fetchone()[0]
    out["class_counts"] = {
        int(cid): int(n)
        for cid, n in cur.execute(
            "select category_id, count(*) from frame_classes group by category_id order by category_id"
        )
    }

    split_counts = Counter()
    room_counts = Counter()
    for seq_dir, seq_name in cur.execute("select seq_dir, seq_name from seqs"):
        split = pathlib.Path(seq_dir).parent.name
        split_counts[split] += 1
        rid = room_id(seq_name)
        if rid is not None:
            room_counts[rid] += 1
    out["split_counts"] = dict(sorted(split_counts.items()))
    out["room_counts"] = dict(sorted(room_counts.items()))
    con.close()
    return out


def print_counter(title: str, counter: Counter | dict) -> None:
    print(f"\n[{title}]")
    for key, value in sorted(counter.items()):
        print(f"{key}\t{value}")


def print_class_counts(class_counts: dict[int, int]) -> None:
    total = sum(class_counts.values())
    print("\n[class_counts]")
    print("id\tname\tcount\tpercent")
    for cid in range(len(CLASS_NAMES)):
        n = int(class_counts.get(cid, 0))
        pct = 100.0 * n / total if total else 0.0
        print(f"{cid}\t{CLASS_NAMES[cid]}\t{n}\t{pct:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-base", type=pathlib.Path, required=True)
    parser.add_argument("--frames-base", type=pathlib.Path, required=True)
    parser.add_argument("--db", type=pathlib.Path, action="append", default=[])
    args = parser.parse_args()

    scan = scan_label_splits(args.labels_base, args.frames_base)
    print_counter("label_split_counts", scan["split_counts"])

    print("\n[label_rooms]")
    for split, rooms in sorted(scan["room_counts"].items()):
        compact = ", ".join(f"{rid}:{n}" for rid, n in sorted(rooms.items()))
        print(f"{split}\t{compact}")

    print("\n[missing_frame_sequences]")
    total_missing = 0
    for split, seqs in sorted(scan["missing"].items()):
        total_missing += len(seqs)
        preview = ", ".join(seqs[:12])
        suffix = "" if len(seqs) <= 12 else ", ..."
        print(f"{split}\t{len(seqs)}\t{preview}{suffix}")
    print(f"TOTAL\t{total_missing}")

    n_regular_no_follow = sum(len(files) for _, _, files in os.walk(args.frames_base))
    n_symlink_entries = sum(1 for p in args.frames_base.rglob("*") if p.is_symlink())
    n_broken_symlinks = sum(
        1 for p in args.frames_base.rglob("*") if p.is_symlink() and not p.exists()
    )
    n_files_follow = sum(
        len(files) for _, _, files in os.walk(args.frames_base, followlinks=True)
    )
    print("\n[frame_storage]")
    print("frames_base\t", args.frames_base)
    print("regular_files_no_follow\t", n_regular_no_follow)
    print("symlink_entries\t", n_symlink_entries)
    print("broken_symlink_entries\t", n_broken_symlinks)
    print("files_following_symlinks\t", n_files_follow)

    for db in args.db:
        info = db_summary(db)
        print(f"\n[db]\t{db}")
        if not info.get("ok"):
            print("unsupported_or_empty_schema")
            continue
        print(f"seq_count\t{info['seq_count']}")
        print(f"frame_count\t{info['frame_count']}")
        print(f"frame_class_pairs\t{info['frame_class_pairs']}")
        print_counter("db_split_counts", info["split_counts"])
        print_counter("db_room_counts", info["room_counts"])
        print_class_counts(info["class_counts"])


if __name__ == "__main__":
    main()
