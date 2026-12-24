from __future__ import annotations

import io
import json
import os
import threading
import unittest
from unittest.mock import Mock, patch

import http_guard as http
import label_stream
import zhurong_worker as w
from fastidle import FastIdle, Gate


class GateTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        running = threading.Event()
        running.set()
        self.active = w.ActiveRequests()
        self.control = w.DynamicControl(w.fallback_levels())
        self.gate = Gate(
            w,
            running,
            w.AdaptivePolicy(1, idle_grace=1),
            self.control,
            self.active,
            lambda: self.now,
        )
        self.gate.cancel = Mock(return_value=True)
        self.rid = f"zhurong-{os.getpid()}-0-" + "a" * 32

    def step(self, **values):
        self.now += 0.5
        metrics = w.MetricsSnapshot(**{"ok": True, **values})
        if self.gate.observe(self.now, self.gate.epoch, metrics):
            self.gate.abort()

    def permit(self):
        for _ in range(2):
            self.step()
            self.assertIsNone(self.gate.assignment(0))
        self.step()
        self.assertEqual(self.gate.assignment(0), (1, w.fallback_levels()[1]))
        self.assertIsNone(self.gate.assignment(1))

    def test_one_second_and_yield(self):
        for event in ({"real_running": 1}, {"real_queued": 1}, {"ok": False}):
            self.permit()
            flag = self.active.register(self.rid)
            self.step(**event)
            self.assertTrue(flag.is_set())
            self.assertIsNone(self.gate.assignment(0))
            self.gate.cancel.assert_called_once_with(w.API_ENDPOINT, self.rid)
            self.active.discard(self.rid)
            self.gate.cancel.reset_mock()

    def test_stale_sample_failed_abort_requires_drain(self):
        self.permit()
        self.active.register(self.rid)
        self.gate.cancel.return_value = False
        old = self.gate.epoch
        self.now += 1
        self.gate.expire()
        self.assertTrue(self.gate.failed)
        self.assertTrue(self.gate.observe(self.now, old, w.MetricsSnapshot(ok=True)))
        self.step()
        self.assertTrue(self.gate.failed)
        self.active.discard(self.rid)
        self.step(burner_running=1)
        self.assertTrue(self.gate.failed)
        self.permit()
        self.assertFalse(self.gate.failed)

    def test_reject_foreign_or_multiple_ids(self):
        self.active.register("other")
        self.assertEqual(self.gate.abort(), 0)
        self.active.register(self.rid)
        self.assertEqual(self.gate.abort(), 0)
        self.gate.cancel.assert_not_called()

    def test_config_rejects_wrong_backend_and_grace(self):
        with patch.dict(os.environ, {"ZHURONG_IDLE_GRACE": "0.1"}), self.assertRaises(ValueError):
            FastIdle("http")
        with patch.object(w, "http_json", return_value=(200, {})), self.assertRaises(ValueError):
            FastIdle("http")

    def test_both_adapters_start_and_revoke_without_network(self):
        info = {
            "enable_metrics": True,
            "enable_priority_scheduling": False,
            "schedule_policy": "shortest-prefill-first",
            "tokenizer_metrics_custom_labels_header": "x-custom-labels",
            "tokenizer_metrics_allowed_custom_labels": ["zhurong_scope"],
        }
        for mode in ("http", "labels"):
            with (
                patch.dict(os.environ, {"ZHURONG_NATIVE_SCOPE": "example"}, clear=True),
                patch.object(w, "http_json", return_value=(200, info)),
                patch.object(http, "sample"),
                patch.object(label_stream, "sample"),
                patch.object(threading.Thread, "start"),
            ):
                adapter = FastIdle(mode)
                c = w.DynamicControl(w.fallback_levels())
                active, policy, stream, _ = adapter.attach(self.gate.running, c)
                self.assertEqual(policy.idle_grace, 1)
                flag = active.register(self.rid)
                self.assertEqual(stream(w.API_ENDPOINT, "model", {}, self.rid, flag)[2], "revoked")
                active.discard(self.rid)


class TailTests(unittest.TestCase):
    def setUp(self):
        self.base = {"/generate": 4, "/v1/chat/completions": 2}
        self.tail = http.FinishedTail()
        self.old = (self.base, {"/generate": 1}, 0, 0)
        self.new = ({**self.base, "/generate": 5}, {"/generate": 2}, 1, 0)

    def confirm(self):
        self.tail.arm(10)
        self.assertTrue(self.tail.inspect(self.old, self.base, None, False, 10.2)[1])
        view, hold = self.tail.inspect(self.old, self.base, None, False, 10.7)
        self.assertFalse(hold)
        self.assertFalse(http.classify(view, self.base, None, False).real_total)
        self.assertEqual(self.old[1]["/generate"], 1)

    def test_fresh_successor_only(self):
        self.confirm()
        view, hold = self.tail.inspect(self.new, self.base, "self", True, 11)
        self.assertFalse(hold)
        self.assertFalse(http.classify(view, self.base, "self", True).real_total)
        for now, fresh in [(13, True), (11, False)]:
            self.confirm()
            view, hold = self.tail.inspect(self.new, self.base, "self", fresh, now)
            self.assertFalse(hold)
            self.assertTrue(http.classify(view, self.base, "self", fresh).real_total)

    def test_new_traffic_invalidates_exception(self):
        for sample in [
            (self.base, self.old[1], 1, 0),
            (self.base, self.old[1], 0, 1),
            (self.base, {"/generate": 2}, 0, 0),
            (self.new[0], self.old[1], 0, 0),
            ({**self.base, "/v1/chat/completions": 3}, self.old[1], 0, 0),
        ]:
            self.confirm()
            view, hold = self.tail.inspect(sample, self.base, None, False, 11)
            self.assertFalse(hold)
            self.assertTrue(http.classify(view, self.base, None, False).real_total)
            self.assertFalse(self.tail.confirmed)

    def test_prefill_and_malformed_loads(self):
        row = {
            "num_active_tokens": 0,
            "num_running_reqs": 0,
            "num_waiting_reqs": 0,
            "num_waiting_uncached_tokens": 512,
        }
        self.assertEqual(http.load_counts({"loads": [row]}), (0, 1))
        row["num_waiting_reqs"] = -1
        with self.assertRaises(ValueError):
            http.load_counts({"loads": [row]})

    def test_only_token_then_done_not_cancelled_is_clean(self):
        rid = f"zhurong-{os.getpid()}-0-" + "a" * 32
        token = (
            b"data: "
            + json.dumps({"meta_info": {"id": rid, "completion_tokens": 1}}).encode()
            + b"\n"
        )
        done = b"data: [DONE]\n"
        for body, cancel, clean in [
            (token + done, False, True),
            (token, False, False),
            (done, False, False),
            (token + done, True, False),
        ]:
            active = http.Owned()
            active.control = w.DynamicControl(w.fallback_levels())
            flag = active.register(rid)
            with patch.object(w, "_opener") as opener:
                opener.return_value.open.return_value = io.BytesIO(body)
                http.stream(active, w.API_ENDPOINT, "", {}, rid, flag)
            if cancel:
                flag.set()
            active.discard(rid)
            self.assertEqual(active.clean, clean)
