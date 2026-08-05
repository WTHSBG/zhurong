#!/usr/bin/env python3
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zhurong_worker import (  # noqa: E402
    AdaptivePolicy,
    MetricsSnapshot,
    aggregate_gpu_samples,
    fallback_levels,
    http_status_ok,
    make_payload,
    needs_abort,
    parse_gpu_output,
    parse_gpu_hosts,
    parse_sglang_metrics,
    profile_for_intensity,
    ramp_levels,
    render_status,
)
from calibrate import PROFILES, build_intensity_levels, is_saturated, warmup_seconds  # noqa: E402


class WorkerPureFunctionTests(unittest.TestCase):
    def test_fallback_profiles_cover_all_levels_and_cap_concurrency(self):
        levels = fallback_levels()
        self.assertEqual(set(levels), set(range(1, 11)))
        self.assertTrue(all(1 <= p["concurrency"] <= 8 for p in levels.values()))
        self.assertEqual(profile_for_intensity(0, levels), levels[1])
        self.assertEqual(profile_for_intensity(99, levels), levels[10])

    def test_parse_gpu_output_rejects_invalid_values(self):
        self.assertEqual(parse_gpu_output("0\n33\n100\nN/A\n-1\n101\n"), [0, 33, 100])

    def test_parse_gpu_hosts_accepts_comma_separated_configuration(self):
        self.assertEqual(
            parse_gpu_hosts("node-a, node-b,,node-c"),
            ["node-a", "node-b", "node-c"],
        )
        self.assertEqual(parse_gpu_hosts(""), ["localhost"])

    def test_aggregate_gpu_samples_reports_all_64_cards(self):
        samples = {f"node-{i}": [i] * 8 for i in range(8)}
        result = aggregate_gpu_samples(samples)
        self.assertEqual(result["gpu_count"], 64)
        self.assertEqual(result["avg_gpu_util"], 4)
        self.assertEqual(result["min_gpu_util"], 0)
        self.assertEqual(result["max_gpu_util"], 7)
        self.assertEqual(result["nodes"]["node-3"]["gpu_util"], [3] * 8)

    def test_status_does_not_suffix_none_latency_with_seconds(self):
        record = {
            "intensity": 1,
            "profile_source": "fallback",
            "profile": {"concurrency": 1, "input_tokens": 0, "max_tokens": 1},
            "requests": {"requests_done": 0, "errors": 0, "avg_latency_s": None},
            "gpu": {"avg_gpu_util": 0, "gpu_count": 64, "nodes": {}},
            "expected_gpu_count": 16,
        }
        status = render_status(record)
        self.assertNotIn("Nones", status)
        self.assertIn("cards=64/16", status)

    def test_http_status_only_accepts_2xx(self):
        self.assertTrue(http_status_ok(200))
        self.assertTrue(http_status_ok(204))
        self.assertFalse(http_status_ok(400))
        self.assertFalse(http_status_ok(500))
        self.assertFalse(http_status_ok(503))

    def test_burner_payload_has_low_priority_rid_and_streaming(self):
        payload = make_payload(
            "MODEL",
            {"concurrency": 1, "input_tokens": 0, "max_tokens": 8},
            stream=True,
            rid="zhurong-test-1",
        )
        self.assertEqual(payload["priority"], -100)
        self.assertEqual(payload["rid"], "zhurong-test-1")
        self.assertTrue(payload["stream"])

    def test_parse_metrics_separates_burner_from_all_real_priorities(self):
        text = """
# HELP sglang:num_running_reqs Number of running requests
sglang:num_running_reqs{model_name="K3",priority=""} 5
sglang:num_running_reqs{model_name="K3",priority="-100"} 3
sglang:num_running_reqs{model_name="K3",priority="0"} 1
sglang:num_running_reqs{model_name="K3",priority="50"} 1
sglang:num_queue_reqs{model_name="K3",priority=""} 3
sglang:num_queue_reqs{model_name="K3",priority="-100"} 2
sglang:num_queue_reqs{model_name="K3",priority="0"} 1
"""
        snapshot = parse_sglang_metrics(text)
        self.assertTrue(snapshot.ok)
        self.assertEqual(snapshot.burner_running, 3)
        self.assertEqual(snapshot.burner_queued, 2)
        self.assertEqual(snapshot.real_running, 2)
        self.assertEqual(snapshot.real_queued, 1)

    def test_parse_metrics_requires_both_scheduler_gauges(self):
        snapshot = parse_sglang_metrics(
            'sglang:num_running_reqs{priority=""} 0\n'
        )
        self.assertFalse(snapshot.ok)

    def test_policy_yields_immediately_and_requires_idle_grace(self):
        policy = AdaptivePolicy(max_intensity=10, idle_grace=60, ramp_interval=15)
        idle = MetricsSnapshot(ok=True)
        busy = MetricsSnapshot(ok=True, real_running=1)

        self.assertEqual(policy.observe(idle, now=100), 0)
        self.assertEqual(policy.mode, "cooldown")
        self.assertEqual(policy.observe(idle, now=159), 0)
        self.assertEqual(policy.observe(idle, now=160), 1)
        self.assertEqual(policy.observe(idle, now=175), 3)
        self.assertEqual(policy.observe(busy, now=176), 0)
        self.assertEqual(policy.mode, "real_busy")
        self.assertEqual(policy.observe(idle, now=200), 0)

    def test_policy_fails_closed_when_metrics_are_unavailable(self):
        policy = AdaptivePolicy(max_intensity=7, idle_grace=0, ramp_interval=10)
        self.assertEqual(policy.observe(MetricsSnapshot(ok=True), now=1), 1)
        self.assertEqual(
            policy.observe(MetricsSnapshot(ok=False, error="http_404"), now=2),
            0,
        )
        self.assertEqual(policy.mode, "metrics_error")

    def test_ramp_levels_never_exceed_requested_maximum(self):
        self.assertEqual(ramp_levels(1), [1])
        self.assertEqual(ramp_levels(5), [1, 3, 5])
        self.assertEqual(ramp_levels(10), [1, 3, 5, 7, 10])

    def test_yield_keeps_aborting_late_worker_races(self):
        self.assertTrue(needs_abort(desired_intensity=0, active_count=1))
        self.assertFalse(needs_abort(desired_intensity=0, active_count=0))
        self.assertFalse(needs_abort(desired_intensity=1, active_count=8))


class CalibrationTests(unittest.TestCase):
    def test_saturation_requires_full_window_and_low_error_rate(self):
        self.assertTrue(is_saturated([90] * 24, errors=0, total=100))
        self.assertFalse(is_saturated([90] * 23, errors=0, total=100))
        self.assertFalse(is_saturated([90] * 23 + [89], errors=0, total=100))
        self.assertFalse(is_saturated([95] * 24, errors=1, total=100))

    def test_calibration_includes_long_generation_candidate(self):
        candidate = PROFILES[-1]
        self.assertEqual(candidate["concurrency"], 8)
        self.assertGreaterEqual(candidate["input_tokens"], 131072)
        self.assertGreaterEqual(candidate["max_tokens"], 16384)

    def test_heavy_prefill_gets_longer_warmup(self):
        self.assertEqual(warmup_seconds({"input_tokens": 8192}), 30)
        self.assertGreaterEqual(warmup_seconds({"input_tokens": 262144}), 60)

    def test_generated_levels_use_saturated_profile_for_level_10(self):
        measured = [
            {"concurrency": 1, "input_tokens": 0, "max_tokens": 2048, "avg_gpu_util": 20},
            {"concurrency": 4, "input_tokens": 8192, "max_tokens": 2048, "avg_gpu_util": 55},
            {"concurrency": 8, "input_tokens": 32768, "max_tokens": 4096, "avg_gpu_util": 93},
        ]
        levels = build_intensity_levels(measured, saturated_index=2)
        self.assertEqual(set(levels), set(range(1, 11)))
        self.assertEqual(levels[10]["concurrency"], 8)
        self.assertEqual(levels[10]["input_tokens"], 32768)
        self.assertTrue(all(p["concurrency"] <= 8 for p in levels.values()))


if __name__ == "__main__":
    unittest.main()
