#!/usr/bin/env python3
"""Normalize completed CoLiDE linear results without recomputing them.

The CoLiDE runner stores groups as, for example::

    results/linear/variant=ev/d=60_s0=480_er=8/

The other SMNC benchmark runners use::

    results/noorder/d60_s0480_er8_result/

This utility copies the former layout into the latter.  It is intentionally
conservative:

* dry-run is the default;
* source files are never modified;
* existing destination files are accepted only when their SHA-256 hashes
  match the source files;
* different or unexpected files inside standardized destination groups abort
  the conversion;
* ``--execute`` verifies every copied file and writes a conversion manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence, Tuple


SOURCE_GROUP_RE = re.compile(
    r"^d=(?P<d>\d+)_s0=(?P<s0>\d+)_er=(?P<er>\d+)$"
)
STANDARD_GROUP_RE = re.compile(
    r"^d(?P<d>\d+)_s0(?P<s0>\d+)_er(?P<er>\d+)_result$"
)


@dataclass(frozen=True)
class FileRecord:
    size: int
    sha256: str


@dataclass(frozen=True)
class GroupPlan:
    d: int
    s0: int
    er: int
    source_dir: Path
    destination_dir: Path
    files: Mapping[str, FileRecord]


def parse_args() -> argparse.Namespace:
    colide_root = Path(__file__).resolve().parents[1]
    default_source = colide_root / "results" / "linear" / "variant=ev"
    default_destination = colide_root / "results" / "noorder"

    parser = argparse.ArgumentParser(
        description=(
            "Copy completed CoLiDE linear results into the common "
            "d*_s0*_er*_result benchmark layout."
        )
    )
    parser.add_argument("--source", type=Path, default=default_source)
    parser.add_argument("--destination", type=Path, default=default_destination)
    parser.add_argument("--expected-groups", type=int, default=61)
    parser.add_argument("--expected-m", type=int, default=5)
    parser.add_argument(
        "--manifest-name",
        default="conversion_manifest.json",
        help="Manifest filename written inside the destination root.",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--execute",
        action="store_true",
        help="Perform the copy. Without this flag the command is a dry-run.",
    )
    action.add_argument(
        "--verify-only",
        action="store_true",
        help="Require and verify an already converted destination tree.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reject_symlink_components(path: Path, label: str) -> None:
    """Reject symlinks in every currently existing component of ``path``."""
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise RuntimeError(f"{label} contains a symlink component: {current}")


def inventory_tree(root: Path) -> Dict[str, FileRecord]:
    if root.is_symlink():
        raise RuntimeError(f"Result group itself must not be a symlink: {root}")
    inventory: Dict[str, FileRecord] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"Symlinks are not allowed in a result group: {path}")
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        inventory[rel] = FileRecord(
            size=int(path.stat().st_size),
            sha256=sha256_file(path),
        )
    return inventory


def standard_group_name(d: int, s0: int, er: int) -> str:
    # Existing SMNC/DAGMA groups use a literal ``s0`` prefix followed by a
    # three-digit value: s0=20 -> ``s0020`` and s0=480 -> ``s0480``.
    return f"d{int(d)}_s0{int(s0):03d}_er{int(er)}_result"


def validate_required_files(group_dir: Path, expected_m: int) -> None:
    summary_path = group_dir / "summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"Missing summary.json: {group_dir}")

    found_m = sorted(
        int(path.name.split("=", 1)[1])
        for path in group_dir.iterdir()
        if path.is_dir() and re.fullmatch(r"m=\d+", path.name)
    )
    wanted_m = list(range(1, expected_m + 1))
    if found_m != wanted_m:
        raise RuntimeError(
            f"Unexpected m directories in {group_dir}: "
            f"found={found_m}, expected={wanted_m}"
        )

    for m in wanted_m:
        m_dir = group_dir / f"m={m}"
        for filename in ("metrics.json", "result.pt"):
            if not (m_dir / filename).is_file():
                raise RuntimeError(f"Missing {filename}: {m_dir}")


def discover_plans(
    source: Path,
    destination: Path,
    expected_groups: int,
    expected_m: int,
) -> Sequence[GroupPlan]:
    reject_symlink_components(source, "Source path")
    reject_symlink_components(destination, "Destination path")
    if not source.is_dir():
        raise RuntimeError(f"Source directory does not exist: {source}")
    source_resolved = source.resolve()
    destination_resolved = destination.resolve()
    if (
        source_resolved == destination_resolved
        or source_resolved in destination_resolved.parents
        or destination_resolved in source_resolved.parents
    ):
        raise RuntimeError(
            "Source and destination must be disjoint; neither may contain the other."
        )
    if expected_groups < 1 or expected_m < 1:
        raise RuntimeError("--expected-groups and --expected-m must be positive.")

    plans = []
    unexpected_dirs = []
    destination_names = set()
    for group_dir in sorted(path for path in source.iterdir() if path.is_dir()):
        if group_dir.is_symlink():
            raise RuntimeError(f"Source group must not be a symlink: {group_dir}")
        match = SOURCE_GROUP_RE.fullmatch(group_dir.name)
        if match is None:
            unexpected_dirs.append(group_dir.name)
            continue
        d = int(match["d"])
        s0 = int(match["s0"])
        er = int(match["er"])
        destination_name = standard_group_name(d, s0, er)
        if destination_name in destination_names:
            raise RuntimeError(f"Destination group collision: {destination_name}")
        destination_names.add(destination_name)

        validate_required_files(group_dir, expected_m=expected_m)
        files = inventory_tree(group_dir)
        plans.append(
            GroupPlan(
                d=d,
                s0=s0,
                er=er,
                source_dir=group_dir,
                destination_dir=destination / destination_name,
                files=files,
            )
        )

    if unexpected_dirs:
        raise RuntimeError(
            "Unrecognized source group directories: " + ", ".join(unexpected_dirs)
        )
    if len(plans) != expected_groups:
        raise RuntimeError(
            f"Expected {expected_groups} source groups, found {len(plans)} in {source}"
        )
    return sorted(plans, key=lambda item: (item.d, item.s0, item.er))


def compare_destination_group(plan: GroupPlan) -> Tuple[Sequence[str], Sequence[str]]:
    """Return (missing_files, conflicts_or_extras) for one destination group."""
    destination = plan.destination_dir
    if not destination.exists():
        return sorted(plan.files), []
    if destination.is_symlink():
        return [], [f"destination group is a symlink: {destination}"]
    if not destination.is_dir():
        return [], [f"destination is not a directory: {destination}"]

    destination_files = inventory_tree(destination)
    source_names = set(plan.files)
    destination_names = set(destination_files)
    missing = sorted(source_names - destination_names)
    problems = []

    for rel in sorted(destination_names - source_names):
        problems.append(f"unexpected destination file: {destination / rel}")
    for rel in sorted(source_names & destination_names):
        if plan.files[rel] != destination_files[rel]:
            problems.append(f"content mismatch: {destination / rel}")
    return missing, problems


def find_unexpected_destination_groups(
    destination: Path,
    plans: Sequence[GroupPlan],
) -> Sequence[Path]:
    if not destination.exists():
        return []
    expected_names = {plan.destination_dir.name for plan in plans}
    return sorted(
        path
        for path in destination.iterdir()
        if path.is_dir()
        and STANDARD_GROUP_RE.fullmatch(path.name)
        and path.name not in expected_names
    )


def preflight_destination(
    destination: Path,
    plans: Sequence[GroupPlan],
) -> Tuple[int, int]:
    missing_count = 0
    existing_count = 0
    problems = []
    for plan in plans:
        missing, group_problems = compare_destination_group(plan)
        missing_count += len(missing)
        existing_count += len(plan.files) - len(missing)
        problems.extend(group_problems)

    for path in find_unexpected_destination_groups(destination, plans):
        problems.append(f"unexpected destination group: {path}")

    if problems:
        preview = "\n".join(f"  - {item}" for item in problems[:20])
        suffix = "" if len(problems) <= 20 else f"\n  ... {len(problems) - 20} more"
        raise RuntimeError(
            f"Destination preflight found {len(problems)} conflict(s):\n"
            f"{preview}{suffix}"
        )
    return missing_count, existing_count


def copy_missing_files(plans: Sequence[GroupPlan]) -> int:
    copied = 0
    for plan in plans:
        reject_symlink_components(plan.destination_dir, "Destination group path")
        for rel, expected_record in sorted(plan.files.items()):
            source_file = plan.source_dir / rel
            destination_file = plan.destination_dir / rel
            if destination_file.exists():
                continue
            destination_file.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(
                prefix=f".{destination_file.name}.",
                suffix=".tmp",
                dir=destination_file.parent,
            )
            os.close(fd)
            temp_path = Path(temp_name)
            try:
                shutil.copy2(source_file, temp_path)
                copied_record = FileRecord(
                    size=int(temp_path.stat().st_size),
                    sha256=sha256_file(temp_path),
                )
                if copied_record != expected_record:
                    raise RuntimeError(
                        f"Temporary copy failed verification: {source_file}"
                    )
                with temp_path.open("rb") as handle:
                    os.fsync(handle.fileno())
                os.replace(temp_path, destination_file)
            finally:
                try:
                    temp_path.unlink()
                except FileNotFoundError:
                    pass
            copied += 1
    return copied


def verify_destination(plans: Sequence[GroupPlan]) -> None:
    problems = []
    for plan in plans:
        missing, group_problems = compare_destination_group(plan)
        problems.extend(f"missing destination file: {plan.destination_dir / rel}" for rel in missing)
        problems.extend(group_problems)
    if problems:
        preview = "\n".join(f"  - {item}" for item in problems[:20])
        suffix = "" if len(problems) <= 20 else f"\n  ... {len(problems) - 20} more"
        raise RuntimeError(
            f"Destination verification found {len(problems)} problem(s):\n"
            f"{preview}{suffix}"
        )


def combined_content_digest(plans: Iterable[GroupPlan]) -> str:
    digest = hashlib.sha256()
    for plan in plans:
        for rel, record in sorted(plan.files.items()):
            line = (
                f"{plan.destination_dir.name}/{rel}\0"
                f"{record.size}\0{record.sha256}\n"
            )
            digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def write_manifest(
    destination: Path,
    manifest_name: str,
    source: Path,
    plans: Sequence[GroupPlan],
) -> Path:
    file_count = sum(len(plan.files) for plan in plans)
    total_bytes = sum(
        record.size for plan in plans for record in plan.files.values()
    )
    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "operation": "copy-and-rename-group-directories",
        "source_root": str(source.resolve()),
        "destination_root": str(destination.resolve()),
        "source_preserved": True,
        "group_count": len(plans),
        "file_count": file_count,
        "total_bytes": total_bytes,
        "combined_content_sha256": combined_content_digest(plans),
        "groups": [
            {
                "d": plan.d,
                "s0": plan.s0,
                "er": plan.er,
                "source": plan.source_dir.name,
                "destination": plan.destination_dir.name,
                "file_count": len(plan.files),
            }
            for plan in plans
        ],
    }

    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / manifest_name
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{manifest_name}.", suffix=".tmp", dir=destination
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, output_path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
    return output_path


def print_plan(plans: Sequence[GroupPlan], verbose: bool) -> None:
    print(f"[PLAN] groups={len(plans)} files={sum(len(p.files) for p in plans)}")
    shown = plans if verbose else plans[:5]
    for plan in shown:
        print(f"[MAP] {plan.source_dir.name} -> {plan.destination_dir.name}")
    if not verbose and len(plans) > len(shown):
        print(f"[MAP] ... {len(plans) - len(shown)} additional groups")


def main() -> None:
    args = parse_args()
    if Path(args.manifest_name).name != args.manifest_name:
        raise RuntimeError("--manifest-name must be a plain filename.")
    # Keep the lexical paths long enough to detect symlink components.  The
    # validation layer resolves them only after rejecting existing symlinks.
    source = args.source.expanduser().absolute()
    destination = args.destination.expanduser().absolute()
    plans = discover_plans(
        source=source,
        destination=destination,
        expected_groups=int(args.expected_groups),
        expected_m=int(args.expected_m),
    )
    print(f"[SOURCE] {source}")
    print(f"[DESTINATION] {destination}")
    print_plan(plans, verbose=bool(args.verbose))

    missing_count, existing_count = preflight_destination(destination, plans)
    print(
        f"[PREFLIGHT] missing_files={missing_count} "
        f"matching_existing_files={existing_count}"
    )

    if args.verify_only:
        if missing_count:
            raise RuntimeError(
                f"Verification requested, but {missing_count} destination files are missing."
            )
        verify_destination(plans)
        print("[VERIFIED] destination matches source byte-for-byte")
        return

    if not args.execute:
        print("[DRY-RUN] no files copied; pass --execute to perform the conversion")
        return

    destination.mkdir(parents=True, exist_ok=True)
    copied = copy_missing_files(plans)
    verify_destination(plans)
    manifest_path = write_manifest(
        destination=destination,
        manifest_name=str(args.manifest_name),
        source=source,
        plans=plans,
    )
    print(f"[COPIED] files={copied}")
    print("[VERIFIED] destination matches source byte-for-byte")
    print(f"[MANIFEST] {manifest_path}")


if __name__ == "__main__":
    main()
