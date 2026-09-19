from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class SummaryBuildResult:
    group_dir: Path
    barrier_dir_name: str
    output_path: Path
    num_m: int
    m_values: List[int]
    mode: str
    d: int
    s0: int
    er: int


def _numeric_dict(d: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in d.items():
        try:
            out[k] = float(v)
        except Exception as e:
            raise TypeError(f"Metric '{k}' is not numeric: {v!r}") from e
    return out


def _stack_metrics(metrics_list: Sequence[Dict[str, Any]]) -> Tuple[List[str], Dict[str, np.ndarray]]:
    if len(metrics_list) == 0:
        return [], {}
    keys = sorted(metrics_list[0].keys())
    out: Dict[str, np.ndarray] = {}
    for k in keys:
        out[k] = np.array([float(m[k]) for m in metrics_list], dtype=np.float64)
    return keys, out


def _mean_std(per_key: Dict[str, np.ndarray]) -> Tuple[Dict[str, float], Dict[str, float]]:
    mean: Dict[str, float] = {}
    std: Dict[str, float] = {}
    for k, v in per_key.items():
        mean[k] = float(np.mean(v))
        std[k] = float(np.std(v))
    return mean, std


def locate_group_dir(
    group_dir: Optional[str | Path] = None,
    *,
    search_root: Optional[str | Path] = None,
    d: Optional[int] = None,
    s0: Optional[int] = None,
    er: Optional[int] = None,
) -> Path:
    if group_dir is not None:
        p = Path(group_dir).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"group_dir does not exist: {p}")
        if not p.is_dir():
            raise NotADirectoryError(f"group_dir is not a directory: {p}")
        return p

    if search_root is None or d is None or s0 is None or er is None:
        raise ValueError("Provide either group_dir, or all of search_root/d/s0/er.")

    root = Path(search_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"search_root does not exist: {root}")

    target_name = f"d{int(d)}_s0{int(s0)}_er{int(er)}_result"
    matches = sorted([p for p in root.rglob(target_name) if p.is_dir()])

    if len(matches) == 0:
        raise FileNotFoundError(f"Cannot find group dir named {target_name!r} under {root}")
    if len(matches) > 1:
        msg = "\n".join(str(p) for p in matches)
        raise RuntimeError(
            f"Found multiple matching group dirs for {target_name!r}. Please pass group_dir directly.\n{msg}"
        )
    return matches[0]


def collect_metrics_for_barrier(
    group_dir: str | Path,
    barrier_dir_name: str,
    *,
    expected_m: Optional[Sequence[int]] = None,
    require_complete_expected_m: bool = False,
) -> Tuple[Dict[str, Any], List[int], List[Dict[str, Any]], List[Dict[str, Any]]]:
    group_dir = Path(group_dir).expanduser().resolve()
    if barrier_dir_name not in {"barrier_A", "barrier_G"}:
        raise ValueError("barrier_dir_name must be 'barrier_A' or 'barrier_G'")

    metric_files = sorted(group_dir.glob(f"m=*/{barrier_dir_name}/metrics.json"))
    if len(metric_files) == 0:
        raise FileNotFoundError(f"No metrics found under {group_dir}/m=*/{barrier_dir_name}/metrics.json")

    expected_m_set = set(int(x) for x in expected_m) if expected_m is not None else None

    rows = []
    for fp in metric_files:
        payload = json.loads(fp.read_text(encoding="utf-8"))
        for need_key in ["d", "s0", "er", "m", "mode", "barrier_on", "raw", "topk"]:
            if need_key not in payload:
                raise KeyError(f"{fp} is missing required key: {need_key}")
        m = int(payload["m"])
        if expected_m_set is not None and m not in expected_m_set:
            continue
        rows.append((m, fp, payload))

    if len(rows) == 0:
        raise ValueError(f"No metrics remain after expected_m filtering for {barrier_dir_name}")

    rows.sort(key=lambda t: t[0])

    payloads: List[Dict[str, Any]] = []
    m_values: List[int] = []
    raw_list: List[Dict[str, Any]] = []
    topk_list: List[Dict[str, Any]] = []

    base_d = base_s0 = base_er = None
    base_mode = None
    base_barrier = None
    raw_keys = None
    topk_keys = None

    for m, fp, payload in rows:
        d = int(payload["d"])
        s0 = int(payload["s0"])
        er = int(payload["er"])
        mode = str(payload["mode"])
        barrier_on = str(payload["barrier_on"])
        raw = _numeric_dict(payload["raw"])
        topk = _numeric_dict(payload["topk"])

        if base_d is None:
            base_d, base_s0, base_er = d, s0, er
            base_mode = mode
            base_barrier = barrier_on
            raw_keys = sorted(raw.keys())
            topk_keys = sorted(topk.keys())
        else:
            if (d, s0, er) != (base_d, base_s0, base_er):
                raise ValueError(
                    f"Inconsistent (d, s0, er) in {fp}: got {(d, s0, er)}, expected {(base_d, base_s0, base_er)}"
                )
            if mode != base_mode:
                raise ValueError(f"Inconsistent mode in {fp}: got {mode}, expected {base_mode}")
            if barrier_on != base_barrier:
                raise ValueError(f"Inconsistent barrier_on in {fp}: got {barrier_on}, expected {base_barrier}")
            if sorted(raw.keys()) != raw_keys:
                raise ValueError(f"Inconsistent raw metric keys in {fp}: {sorted(raw.keys())} != {raw_keys}")
            if sorted(topk.keys()) != topk_keys:
                raise ValueError(f"Inconsistent topk metric keys in {fp}: {sorted(topk.keys())} != {topk_keys}")

        payloads.append(payload)
        m_values.append(m)
        raw_list.append(raw)
        topk_list.append(topk)

    if len(set(m_values)) != len(m_values):
        raise ValueError(f"Duplicate m values found for {barrier_dir_name}: {m_values}")

    m_values_sorted = sorted(m_values)
    if require_complete_expected_m and expected_m_set is not None:
        missing = sorted(expected_m_set - set(m_values_sorted))
        extra = sorted(set(m_values_sorted) - expected_m_set)
        if missing or extra:
            raise ValueError(
                f"Mismatch in m coverage for {barrier_dir_name}. Missing={missing}, Extra={extra}, Found={m_values_sorted}"
            )

    base_info = {
        "d": int(base_d),
        "s0": int(base_s0),
        "er": int(base_er),
        "mode": str(base_mode),
        "barrier_on": str(base_barrier),
    }
    return base_info, m_values_sorted, raw_list, topk_list


def build_summary_for_barrier(
    group_dir: str | Path,
    barrier_dir_name: str,
    *,
    expected_m: Optional[Sequence[int]] = None,
    require_complete_expected_m: bool = False,
    overwrite: bool = True,
    preview: bool = True,
) -> SummaryBuildResult:
    group_dir = Path(group_dir).expanduser().resolve()

    base_info, m_values, raw_list, topk_list = collect_metrics_for_barrier(
        group_dir,
        barrier_dir_name,
        expected_m=expected_m,
        require_complete_expected_m=require_complete_expected_m,
    )

    _, per_key_raw = _stack_metrics(raw_list)
    _, per_key_topk = _stack_metrics(topk_list)
    mean_raw, std_raw = _mean_std(per_key_raw)
    mean_topk, std_topk = _mean_std(per_key_topk)

    summary = {
        "d": int(base_info["d"]),
        "s0": int(base_info["s0"]),
        "er": int(base_info["er"]),
        "num_m": int(len(m_values)),
        "mode": str(base_info["mode"]),
        "barrier_on": str(base_info["barrier_on"]),
        "raw_mean": mean_raw,
        "raw_std": std_raw,
        "topk_mean": mean_topk,
        "topk_std": std_topk,
    }

    output_path = group_dir / f"summary_{barrier_dir_name}.json"
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists and overwrite=False: {output_path}")

    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if preview:
        print("=" * 80)
        print(f"Built {output_path.name}")
        print(f"group_dir : {group_dir}")
        print(f"barrier   : {barrier_dir_name}  (barrier_on={base_info['barrier_on']})")
        print(f"mode      : {base_info['mode']}")
        print(f"(d, s0, er): ({base_info['d']}, {base_info['s0']}, {base_info['er']})")
        print(f"m used    : {m_values}")
        print(f"num_m     : {len(m_values)}")
        print("-" * 80)
        print("raw_mean keys :", sorted(mean_raw.keys()))
        print("topk_mean keys:", sorted(mean_topk.keys()))

    return SummaryBuildResult(
        group_dir=group_dir,
        barrier_dir_name=barrier_dir_name,
        output_path=output_path,
        num_m=len(m_values),
        m_values=m_values,
        mode=str(base_info["mode"]),
        d=int(base_info["d"]),
        s0=int(base_info["s0"]),
        er=int(base_info["er"]),
    )


def build_all_summaries_for_group(
    group_dir: Optional[str | Path] = None,
    *,
    search_root: Optional[str | Path] = None,
    d: Optional[int] = None,
    s0: Optional[int] = None,
    er: Optional[int] = None,
    barriers: Sequence[str] = ("barrier_A", "barrier_G"),
    expected_m: Optional[Sequence[int]] = None,
    require_complete_expected_m: bool = False,
    overwrite: bool = True,
) -> List[SummaryBuildResult]:
    resolved_group_dir = locate_group_dir(group_dir, search_root=search_root, d=d, s0=s0, er=er)

    results: List[SummaryBuildResult] = []
    for barrier_dir_name in barriers:
        barrier_path_exists = any(resolved_group_dir.glob(f"m=*/{barrier_dir_name}/metrics.json"))
        if not barrier_path_exists:
            print(f"[skip] No metrics found for {barrier_dir_name} under {resolved_group_dir}")
            continue

        result = build_summary_for_barrier(
            resolved_group_dir,
            barrier_dir_name,
            expected_m=expected_m,
            require_complete_expected_m=require_complete_expected_m,
            overwrite=overwrite,
            preview=True,
        )
        results.append(result)

    if len(results) == 0:
        raise FileNotFoundError(f"No barrier metrics found under {resolved_group_dir}")

    print("=" * 80)
    print("Done. Output files:")
    for r in results:
        print(" -", r.output_path)
    return results


def _parse_expected_m(s: Optional[str]) -> Optional[List[int]]:
    if s is None:
        return None
    vals = [int(x.strip()) for x in s.split(",") if x.strip()]
    return vals if vals else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild summary_barrier_*.json from existing per-m metrics.json files.")
    parser.add_argument("--group-dir", type=str, default=None)
    parser.add_argument("--search-root", type=str, default=None)
    parser.add_argument("--d", type=int, default=None)
    parser.add_argument("--s0", type=int, default=None)
    parser.add_argument("--er", type=int, default=None)
    parser.add_argument("--barriers", type=str, default="barrier_A,barrier_G")
    parser.add_argument("--expected-m", type=str, default=None, help='comma list like "1,2,3,4,5"')
    parser.add_argument("--require-complete-expected-m", action="store_true")
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args()

    barriers = tuple(x.strip() for x in args.barriers.split(",") if x.strip())
    expected_m = _parse_expected_m(args.expected_m)

    results = build_all_summaries_for_group(
        group_dir=args.group_dir,
        search_root=args.search_root,
        d=args.d,
        s0=args.s0,
        er=args.er,
        barriers=barriers,
        expected_m=expected_m,
        require_complete_expected_m=bool(args.require_complete_expected_m),
        overwrite=not bool(args.no_overwrite),
    )

    print("\nRead-back check:")
    for r in results:
        payload = json.loads(r.output_path.read_text(encoding="utf-8"))
        required = ["d", "s0", "er", "num_m", "mode", "barrier_on", "raw_mean", "raw_std", "topk_mean", "topk_std"]
        missing = [k for k in required if k not in payload]
        if missing:
            raise KeyError(f"{r.output_path} missing keys: {missing}")
        print(f"[ok] {r.output_path.name} | num_m={payload['num_m']} | mode={payload['mode']} | barrier_on={payload['barrier_on']}")


if __name__ == "__main__":
    main()
