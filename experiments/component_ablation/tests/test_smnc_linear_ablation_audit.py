"""Audit baseline adapters, failure-aware pairing and resumable experiment tables."""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smnc_linear_ablation import (
    AblationConfig, LinearAblationSolver, fit_official_dagma, variant_config,
)
from run_smnc_linear_ablation import evaluate, json_write, main, summarize, write_csv


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def result(mid, variant, dshd, status="success"):
    record = dict(d=3, s0=3, er=1, m=mid, variant=variant, status=status)
    if status == "success":
        metric = dict(shd_directed_edgewise=dshd, f1_dir=0.5, is_dag=True)
        record.update(raw=metric, topk=dict(metric), runtime_seconds=0.1)
    return record


def test_pairing_excludes_unmatched_success_and_reports_failures(tmp_path):
    json_write(tmp_path / "manifest.json", dict(
        datasets=[dict(d=3, s0=3, er=1, m=m) for m in (1, 2, 3)],
        variants=["closure_raw", "smnc"]))
    records = [result(1, "closure_raw", 4), result(1, "smnc", 2),
               result(2, "closure_raw", 100), result(2, "smnc", None, "failed")]
    summarize(tmp_path, records)
    pair = rows(tmp_path / "paired_summary.csv")[0]
    assert pair["component"] == "normalization"
    assert pair["n_expected"] == "3" and pair["n_paired"] == "1"
    assert pair["n_failed_pair"] == "1" and pair["n_pending_pair"] == "1"
    assert float(pair["dshd_improvement_mean"]) == 2  # NOT based on unpaired 100
    assert pair["dshd_improvement_std"] == ""  # no invented SD for n=1
    status = json.loads((tmp_path / "run_status.json").read_text())
    assert status == dict(success=3, failed=1, pending=2, selected_records=4, planned_records=6)
    counts = rows(tmp_path / "counts.csv")
    assert next(r for r in counts if r["variant"] == "smnc")["n_failed"] == "1"


def test_all_failed_group_remains_visible(tmp_path):
    summarize(tmp_path, [result(1, "smnc", None, "failed")])
    summary = rows(tmp_path / "summary.csv")
    assert len(summary) == 2  # raw and topk, both with no successful score
    assert all(r["n_failed"] == "1" and r["shd_directed_edgewise_mean"] == "" for r in summary)


def test_empty_csv_clears_stale_table(tmp_path):
    path = tmp_path / "table.csv"
    write_csv(path, [dict(old_result=1)])
    write_csv(path, [])
    assert path.read_text() == ""


def test_resume_rebuilds_deleted_summary(tmp_path):
    args = ["--smoke", "--device", "cpu", "--out-dir", str(tmp_path)]
    assert main(args) == 0
    expected = (tmp_path / "paired_summary.csv").read_text()
    (tmp_path / "paired_summary.csv").unlink()
    assert main(args + ["--resume"]) == 0
    assert (tmp_path / "paired_summary.csv").read_text() == expected
    assert json.loads((tmp_path / "run_status.json").read_text())["pending"] == 0


def test_duplicate_summary_records_raise(tmp_path):
    rec = result(1, "smnc", 2)
    with pytest.raises(ValueError, match="Duplicate run"):
        summarize(tmp_path, [rec, rec])


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_prediction_cannot_be_scored(value):
    with pytest.raises(FloatingPointError, match="nonfinite"):
        evaluate(torch.tensor([[0., value], [0., 0.]]), np.zeros((2, 2)), 0.1, 1)


@pytest.mark.parametrize("field,value", [("adam_eps", 1e-6), ("s_increase", 0.2),
                                         ("lr_shrink", 0.8), ("lr_min", 1e-12)])
def test_official_reference_rejects_silently_ignored_parameters(field, value):
    cfg = replace(variant_config(AblationConfig(), "dagma_official"), **{field: value})
    with pytest.raises(ValueError, match=f"Official DAGMA fixes {field}"):
        fit_official_dagma(torch.zeros(10, 3, dtype=torch.float64), cfg)


def test_config_integer_budget_is_checked():
    with pytest.raises(ValueError, match="positive integer"):
        AblationConfig(max_iter=2.5).validate()


@pytest.mark.parametrize("seed", [2, 19, 42])
def test_official_package_short_trajectory_matches_torch(seed):
    """Requires the real installed package; no mock or NumPy stand-in fallback."""
    pytest.importorskip("dagma.linear", reason="Install official dagma for package parity tests")
    rng = np.random.default_rng(seed)
    x = torch.tensor(rng.normal(size=(80, 4)), dtype=torch.float64)
    original = x.clone()
    cfg = variant_config(AblationConfig(T=2, s=(1., 0.9), warm_iter=10,
                         max_iter=15, checkpoint=5, lr=1e-3), "dagma_official")
    official, audit = fit_official_dagma(x, cfg)
    solver = LinearAblationSolver(cfg)
    matched = solver.fit(x)
    torch.testing.assert_close(official, matched, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    assert audit["total_updates"] == solver.total_updates == 25
    assert audit["minimize_calls"] == 2
    assert all(a["success"] and a["retry"] == 0 for a in audit["attempts"])
