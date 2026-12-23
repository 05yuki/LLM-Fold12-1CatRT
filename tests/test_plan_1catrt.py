#!/usr/bin/env python3
"""Unit tests for model-agnostic physics-based 1CatRT launch planner."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import plan_1catrt as planner


class TestPhysicsPlanner(unittest.TestCase):
    def test_zero_model_name_branches(self) -> None:
        src = (Path(__file__).resolve().parent.parent / "tools" / "plan_1catrt.py").read_text().lower()
        for forbidden in ("qwen", "gemma", "mistral", "nemochonk", "muse", "deepseek", "inkling"):
            self.assertNotIn(forbidden, src, f"Model-name branch leaked into plan_1catrt.py: {forbidden}")

    def test_tight_moe_16g_selects_1024_and_single_conc(self) -> None:
        d = planner.derive_runtime_params(
            total_gib=16.0,
            min_free_gib=15.76,
            est_weight_gib=13.44,
            hidden_size=2048,
            dense_inter=512,
            moe_inter=512,
            num_experts=256,
            top_k=8,
            tp=4,
            has_swa=False,
            assist_kind="none",
            cpu_kv_enabled=False,
            req_max_conc=None,
            req_chunk=None,
        )
        self.assertEqual(d["prefill_chunk"], 1024)
        self.assertEqual(d["max_concurrency"], 1)
        self.assertEqual(d["gpu_memory_util"], 0.98)

    def test_roomy_dense_16g_selects_4096_and_conc4(self) -> None:
        d = planner.derive_runtime_params(
            total_gib=16.0,
            min_free_gib=15.76,
            est_weight_gib=10.79,
            hidden_size=5376,
            dense_inter=21504,
            moe_inter=0,
            num_experts=0,
            top_k=1,
            tp=4,
            has_swa=True,
            assist_kind="qonly_mtp",
            cpu_kv_enabled=False,
            req_max_conc=None,
            req_chunk=None,
        )
        self.assertEqual(d["prefill_chunk"], 4096)
        self.assertEqual(d["max_concurrency"], 4)
        self.assertEqual(d["gpu_memory_util"], 0.95)

    def test_dflash2_and_cpu_kv_force_single_conc(self) -> None:
        for assist, cpu_kv in (("dflash2", False), ("none", True)):
            d = planner.derive_runtime_params(
                total_gib=16.0,
                min_free_gib=15.76,
                est_weight_gib=10.7,
                hidden_size=6656,
                dense_inter=19968,
                moe_inter=0,
                num_experts=0,
                top_k=1,
                tp=4,
                has_swa=True,
                assist_kind=assist,
                cpu_kv_enabled=cpu_kv,
                req_max_conc=None,
                req_chunk=None,
            )
            self.assertEqual(d["max_concurrency"], 1)
            self.assertEqual(d["prefill_chunk"], 4096)

    def test_util_scales_with_vram_size(self) -> None:
        # On an 80 GiB GPU, a 0.80 GiB safety margin corresponds to 0.98 (capped), not wasting 4 GiB at 0.95.
        d = planner.derive_runtime_params(
            total_gib=80.0,
            min_free_gib=79.5,
            est_weight_gib=20.0,
            hidden_size=5120,
            dense_inter=17408,
            moe_inter=0,
            num_experts=0,
            top_k=1,
            tp=1,
            has_swa=False,
            assist_kind="none",
            cpu_kv_enabled=False,
            req_max_conc=None,
            req_chunk=None,
        )
        self.assertEqual(d["prefill_chunk"], 4096)
        self.assertEqual(d["max_concurrency"], 4)
        self.assertEqual(d["gpu_memory_util"], 0.98)

    def test_nested_moe_config_extraction(self) -> None:
        cfg = {"dim": 3072, "hidden_dim": 12288, "moe": {"num_experts": 128, "num_experts_per_tok": 6, "intermediate_size": 1536}}
        h, di, mi, ne, tk = planner._extract_arch_dims(cfg)
        self.assertEqual((h, di, mi, ne, tk), (3072, 12288, 1536, 128, 6))


if __name__ == "__main__":
    unittest.main()
