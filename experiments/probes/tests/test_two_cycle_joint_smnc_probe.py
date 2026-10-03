"""Run with unittest or pytest; uses the repository solver, not a mock backend."""
from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import math
import os
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest

import torch

PROBE = Path(__file__).resolve().parents[1] / "two_cycle_joint_smnc_probe.py"
spec = importlib.util.spec_from_file_location("two_cycle_probe_under_test", PROBE)
assert spec is not None and spec.loader is not None
probe = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = probe
spec.loader.exec_module(probe)
SOLVER_PATH = Path(os.environ.get("SMNC_PROBE_SOLVER_FILE", str(probe.DEFAULT_SOLVER)))


class TwoCycleProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.module = probe.load_solver(SOLVER_PATH)
        cls.cfg = probe.Settings(d=16, short_length=4, steps=7, record_every=5)

    def problem(self, lengths=(4, 8), d=16):
        return probe.build_problem(d, lengths, 0.8, 0.2)

    def parts(self, p, method="smnc", cfg=None, z=None):
        cfg = cfg or replace(self.cfg, d=p.d)
        z = p.initial_logits(cfg.tau_g) if z is None else z
        parts = probe.objective_parts(z, p, probe.make_model(self.module, p),
            probe.make_cfg(self.module, cfg, method), cfg, method)
        return z, parts

    def test_two_disjoint_cycle_masks(self):
        p = self.problem()
        self.assertEqual(int(p.mask.sum()), 12)
        self.assertEqual(int(torch.diagonal(p.mask).sum()), 0)
        self.assertEqual(int(p.mask[:4, 4:].sum() + p.mask[4:, :4].sum()), 0)
        self.assertEqual(p.edge_j[3].item(), 0)
        self.assertEqual(p.edge_j[11].item(), 4)

    def test_initial_gates_and_zero_fidelity_gradient(self):
        p = self.problem()
        z, parts = self.parts(p)
        torch.testing.assert_close(parts[-1], p.target, atol=1e-15, rtol=0)
        self.assertLess(parts[1].item(), 1e-28)
        grad = torch.autograd.grad(parts[1], z)[0]
        torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-14, rtol=0)

    def test_gate_temperature_preserves_initial_values(self):
        p = self.problem()
        z, parts = self.parts(p, cfg=replace(self.cfg, tau_g=0.3))
        torch.testing.assert_close(parts[-1], p.target, atol=1e-15, rtol=0)

    def test_fixed_ambient_rounds_not_cycle_lengths(self):
        for method in ("raw", "smnc"):
            cfg = probe.make_cfg(self.module, probe.Settings(d=65), method)
            self.assertEqual(cfg.smnc_rounds, 7)
            self.assertEqual(cfg.head_dtype, "float64")
            self.assertEqual(cfg.smnc_logit_clip, 0)
        self.assertEqual(probe.make_cfg(self.module, self.cfg, "raw").cycle_head, "unnorm_final")
        self.assertEqual(probe.make_cfg(self.module, self.cfg, "smnc").cycle_head, "smnc_final")

    def test_loss_uses_exactly_same_requested_mu(self):
        p = self.problem()
        for method in ("raw", "smnc"):
            _, parts = self.parts(p, method=method, cfg=replace(self.cfg, mu_cycle=17.0))
            torch.testing.assert_close(parts[0], parts[1] + parts[2] + 17 * parts[3])

    def test_analytical_logdet_value_and_gradient(self):
        p = self.problem()
        z, parts = self.parts(p)
        gates = parts[-1]
        analytic = sum(-torch.log1p(-gates[sl].square().prod()) for sl in p.slices)
        torch.testing.assert_close(parts[2], analytic, rtol=1e-12, atol=1e-14)
        actual_grad = torch.autograd.grad(parts[2], z, retain_graph=True)[0]
        exact_grad = torch.autograd.grad(analytic, z)[0]
        torch.testing.assert_close(actual_grad, exact_grad, rtol=1e-11, atol=1e-14)

    def test_two_invalid_blocks_not_accepted_by_positive_determinant(self):
        p = self.problem(lengths=(4, 4))
        z = p.initial_logits(1.0)
        _, G = p.matrices(z, 1.0)
        sign, _ = torch.linalg.slogdet(0.1 * torch.eye(p.d, dtype=torch.float64) - G.square())
        self.assertGreater(sign.item(), 0)
        with self.assertRaisesRegex(RuntimeError, "Outside DAGMA domain"):
            probe.dagma_logdet(G, p.target, p, 0.1)

    def test_disconnected_block_gradients_equal_isolated_at_same_d(self):
        p = self.problem()
        for method in ("raw", "smnc"):
            z, parts = self.parts(p, method)
            both = torch.autograd.grad(parts[0], z)[0]
            for length, sl in zip(p.lengths, p.slices):
                single = self.problem(lengths=(length,))
                zs, sp = self.parts(single, method)
                isolated = torch.autograd.grad(sp[0], zs)[0]
                torch.testing.assert_close(both[sl], isolated, rtol=1e-11, atol=1e-13)

    def test_exact_and_stable_backends_value_and_gradient(self):
        p = self.problem()
        for method in ("raw", "smnc"):
            z, parts = self.parts(p, method)
            zg, pg = self.parts(p, method, replace(self.cfg, backend="stable_gemm"))
            torch.testing.assert_close(parts[0], pg[0], rtol=1e-11, atol=1e-13)
            torch.testing.assert_close(torch.autograd.grad(parts[0], z)[0],
                torch.autograd.grad(pg[0], zg)[0], rtol=1e-10, atol=1e-12)

    def test_q_gradients_match_finite_differences(self):
        p = self.problem()
        eps = 1e-5
        for method in ("raw", "smnc"):
            z, parts = self.parts(p, method)
            grad = torch.autograd.grad(parts[0], z)[0]
            for index in (3, 11):
                plus, minus = z.detach().clone(), z.detach().clone()
                plus[index] += eps
                minus[index] -= eps
                _, pp = self.parts(p, method, z=plus)
                _, pm = self.parts(p, method, z=minus)
                numerical = (pp[0] - pm[0]) / (2 * eps)
                self.assertAlmostEqual(grad[index].item(), numerical.item(), places=8)

    def test_masked_entries_have_zero_closure_gradient(self):
        p = self.problem()
        Z = torch.zeros((p.d, p.d), dtype=torch.float64, requires_grad=True)
        loss = probe.closure_loss(probe.make_model(self.module, p), Z,
                                  probe.make_cfg(self.module, self.cfg, "smnc"))
        grad = torch.autograd.grad(loss, Z)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertEqual(torch.count_nonzero(grad[p.mask == 0]).item(), 0)

    def test_no_cycles_in_disconnected_paths_has_zero_cycle_loss(self):
        p = self.problem()
        p.mask[p.edge_i[3], p.edge_j[3]] = 0
        p.mask[p.edge_i[11], p.edge_j[11]] = 0
        for method in ("raw", "smnc"):
            _, parts = self.parts(p, method)
            self.assertEqual(parts[3].item(), 0.0)

    def test_threshold_metrics_distinguish_any_break_and_selective_break(self):
        p = self.problem()
        gates = p.target.clone()
        self.assertEqual(probe.threshold_metrics(gates, p, 0.1)["remaining_cycles"], 2)
        gates[3] = 0.05
        self.assertEqual(probe.threshold_metrics(gates, p, 0.1)["remaining_cycles"], 1)
        gates[4] = 0.05  # Break long cycle on a path edge, NOT its q-edge.
        metrics = probe.threshold_metrics(gates, p, 0.1)
        self.assertTrue(metrics["dag_success"])
        self.assertFalse(metrics["selective_success"])
        self.assertEqual(metrics["extra_path_edges_removed"], 1)
        self.assertTrue(probe.is_dag_after_threshold(gates, p, 0.1))
        gates[4], gates[11] = 0.8, 0.05
        self.assertTrue(probe.threshold_metrics(gates, p, 0.1)["selective_success"])

    def test_threshold_equality_is_retained(self):
        p = self.problem()
        gates = p.target.clone()
        gates[3] = 0.1
        self.assertFalse(probe.threshold_metrics(gates, p, 0.1)["short_broken"])

    def test_per_cycle_retention_not_pooled(self):
        p = self.problem()
        gates = p.target.clone()
        gates[:3] = 0.4
        metrics = probe.threshold_metrics(gates, p, 0.1)
        self.assertAlmostEqual(metrics["short_path_retention"], 0.5)
        self.assertAlmostEqual(metrics["long_path_retention"], 1.0)

    def test_equal_cycles_have_symmetric_trajectories(self):
        p = self.problem(lengths=(4, 4))
        for method in probe.METHODS:
            _, trace, _ = probe.run_variant(self.module, self.cfg, p, method)
            for row in trace:
                self.assertAlmostEqual(row["short_q_gate"], row["long_q_gate"], places=12)

    def test_zero_cycle_weight_matches_logdet_optimization(self):
        p = self.problem()
        cfg = replace(self.cfg, mu_cycle=0)
        results = [probe.run_variant(self.module, cfg, p, method)[0] for method in probe.METHODS]
        for other in results[1:]:
            torch.testing.assert_close(torch.tensor(results[0]["final_edge_gates"]),
                                       torch.tensor(other["final_edge_gates"]))

    def test_final_trace_is_post_update_and_records_last_step(self):
        p = self.problem()
        final, trace, _ = probe.run_variant(self.module, self.cfg, p, "smnc")
        self.assertEqual([row["step"] for row in trace], [0, 5, 7])
        z = torch.logit(torch.tensor(final["final_edge_gates"], dtype=torch.float64))
        _, parts = self.parts(p, "smnc", z=z)
        self.assertAlmostEqual(parts[0].item(), final["objective"], places=12)
        self.assertEqual(final["steps_completed"], 7)

    def test_no_early_stopping_or_hard_deletion(self):
        cfg = replace(self.cfg, d=8, steps=8, mu_cycle=1000, record_every=1)
        p = self.problem(lengths=(4, 4), d=8)
        final, trace, _ = probe.run_variant(self.module, cfg, p, "smnc")
        self.assertIsNotNone(final["first_dag_success_step"])
        self.assertLess(final["first_dag_success_step"], cfg.steps)
        self.assertEqual(len(trace), 9)
        self.assertTrue(all(g > 0 for g in final["final_edge_gates"]))

    def test_table4_single_cycle_values_in_disjoint_pair_at_same_d(self):
        # Separability lets (4,16) at d=32 recover the reported single-cycle gates.
        cfg = replace(self.cfg, d=32, steps=500, record_every=500)
        p = self.problem(lengths=(4, 16), d=32)
        expected = {"raw": (0.03918, 0.1045), "smnc": (0.1605, 0.007290)}
        for method, values in expected.items():
            final, _, _ = probe.run_variant(self.module, cfg, p, method)
            self.assertAlmostEqual(final["short_q_gate"], values[0], delta=5e-5)
            self.assertAlmostEqual(final["long_q_gate"], values[1], delta=5e-5)

    def test_validation_rejects_bad_parameters(self):
        cases = ((replace(self.cfg, d=10), [8]), (self.cfg, [1]),
                 (replace(self.cfg, mu_cycle=float("nan")), [8]),
                 (replace(self.cfg, q=0.05), [8]), (replace(self.cfg, steps=0), [8]),
                 (replace(self.cfg, device="mps"), [8]), (self.cfg, [8, 8]))
        for cfg, lengths in cases:
            with self.assertRaises(ValueError):
                cfg.validate(lengths)

    def test_dry_run_does_not_write_results(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "not_created"
            with contextlib.redirect_stdout(io.StringIO()):
                probe.main(["--solver-file", str(SOLVER_PATH), "--d", "8", "--long-lengths", "4",
                            "--dry-run", "--out-dir", str(out)])
            self.assertFalse(out.exists())

    def test_cli_outputs_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            args = ["--solver-file", str(SOLVER_PATH), "--d", "8", "--long-lengths", "4",
                    "--steps", "2", "--no-plots", "--out-dir", str(out)]
            with contextlib.redirect_stdout(io.StringIO()):
                probe.main(args)
            self.assertTrue((out / "COMPLETED.json").is_file())
            self.assertEqual(json.loads((out / "config.json").read_text())["gradient_matching"], False)
            with (out / "optimization_summary.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 3)
            with self.assertRaises(FileExistsError):
                probe.main(args)


if __name__ == "__main__":
    unittest.main()
