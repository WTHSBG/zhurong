import unittest

from spf_guard import NativeObserver, telemetry


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.now = 10
        self.g = NativeObserver("test-scope", "owned-", clock=lambda: self.now)

    def observe(self, running=0, queued=0, count=1, ok=True, pending=0):
        return self.g.observe(
            {"ok": ok, "real_queued": pending},
            {"running": running, "queued": queued, "real_first": count},
        )

    def activate(self):
        self.observe()
        self.g.register("owned-1")
        self.g.progress("owned-1")

    def test_idle_then_only_acknowledged_owned(self):
        self.activate()
        self.assertEqual(self.observe(1)["burner_running"], 1)

    def test_unacknowledged_is_fail_closed(self):
        self.observe()
        self.g.register("owned-1")
        self.assertFalse(self.observe(1)["ok"])

    def test_native_real_running(self):
        self.activate()
        self.assertGreater(self.observe(2)["real_running"], 0)

    def test_waiter_revokes_permit(self):
        self.activate()
        self.assertGreater(self.observe(1, queued=1)["real_queued"], 0)

    def test_hidden_long_prefill_revokes(self):
        self.activate()
        self.assertGreater(self.observe(1, pending=1)["real_queued"], 0)

    def test_real_first_token_revokes_even_stale_running(self):
        self.activate()
        self.assertGreater(self.observe(1, count=2)["real_running"], 0)

    def test_real_latch_does_not_clear_while_single_stream(self):
        self.activate()
        self.observe(1, count=2)
        self.assertGreater(self.observe(1, count=2)["real_running"], 0)

    def test_counter_reset_is_not_idle(self):
        self.activate()
        self.assertGreater(self.observe(1, count=0)["real_running"], 0)

    def test_missing_telemetry_revokes(self):
        self.activate()
        self.assertFalse(self.observe(1, ok=False)["ok"])

    def test_stale_heartbeat_is_fail_closed(self):
        self.activate()
        self.now = 13
        self.assertFalse(self.observe(1)["ok"])

    def test_finish_immediately_revokes_control(self):
        self.activate()
        events = []
        self.g.on_boundary = lambda: events.append(1)
        self.g.finish("owned-1")
        self.assertEqual(events, [1])
        self.assertFalse(self.observe(1)["ok"])
        self.assertGreater(self.observe(1)["real_running"], 0)

    def test_must_reach_native_idle_after_finish(self):
        self.activate()
        self.g.finish("owned-1")
        self.assertFalse(self.observe(1)["ok"])
        self.assertGreater(self.observe(1)["real_running"], 0)
        self.assertEqual(self.observe(0)["real_running"], 0)

    def test_nonowned_never_tracked(self):
        with self.assertRaises(ValueError):
            self.g.register("customer-request")
        self.g.progress("customer-request")
        self.g.finish("customer-request")
        self.assertEqual(self.g.owned, {})

    def test_overlap_owned_is_fail_closed(self):
        self.activate()
        self.g.register("owned-2")
        self.g.progress("owned-2")
        self.assertGreater(self.observe(1)["real_running"], 0)

    def test_successful_finish_resumes_only_after_native_idle(self):
        self.activate()
        self.g.complete("owned-1")
        events = []
        self.g.on_boundary = lambda: events.append("paused")
        self.g.finish("owned-1")
        self.assertEqual(events, ["paused"])
        self.assertTrue(self.observe(1)["hold_idle"])
        idle = self.observe(0)
        self.assertTrue(idle["ok"])
        self.assertEqual(idle["real_running"], 0)
        self.assertFalse(self.g.boundary_pending)
        self.g.register("owned-2")
        self.g.progress("owned-2")
        self.assertEqual(self.observe(1)["burner_running"], 1)

    def test_successful_finish_real_counter_changes_still_yield(self):
        self.activate()
        self.g.complete("owned-1")
        self.g.finish("owned-1")
        self.assertGreater(self.observe(0, count=2)["real_running"], 0)

    def test_successful_finish_real_counter_reset_still_yields(self):
        self.activate()
        self.g.complete("owned-1")
        self.g.finish("owned-1")
        self.assertGreater(self.observe(0, count=0)["real_running"], 0)

    def test_successful_finish_queue_and_prefill_still_yield(self):
        for field in ["queued", "pending"]:
            self.setUp()
            self.activate()
            self.g.complete("owned-1")
            self.g.finish("owned-1")
            self.assertGreater(self.observe(**{field: 1})["real_queued"], 0)

    def test_successful_finish_metrics_error_loses_clean_permission(self):
        self.activate()
        self.g.complete("owned-1")
        self.g.finish("owned-1")
        self.assertFalse(self.observe(ok=False)["ok"])
        self.assertFalse(self.observe()["ok"])

    def test_successful_finish_drain_wait_is_bounded(self):
        self.activate()
        self.g.complete("owned-1")
        self.g.finish("owned-1")
        self.assertTrue(self.observe(1)["hold_idle"])
        self.now += 2.1
        self.assertGreater(self.observe(1)["real_running"], 0)

    def test_stream_tail_at_native_idle_only_temporarily_holds(self):
        self.activate()
        self.assertTrue(self.observe(0)["hold_idle"])
        self.now += 2.1
        self.assertFalse(self.observe(0)["ok"])

    def test_no_successful_handoff_after_real_latch(self):
        self.activate()
        self.observe(1, count=2)
        self.g.complete("owned-1")
        self.g.finish("owned-1")
        self.assertFalse(self.observe(0, count=2)["ok"])

    def test_generation_changes_at_local_ownership_boundaries(self):
        g = self.g.generation
        self.activate()
        self.assertGreater(self.g.generation, g)
        g = self.g.generation
        self.g.finish("owned-1")
        self.assertGreater(self.g.generation, g)

    def test_nonowned_completion_does_not_grant_permission(self):
        self.g.complete("customer")
        self.assertEqual(self.g.completed, set())

    def test_all_nonown_custom_labels_are_real(self):
        text = 'sglang:num_running_reqs{} 1\nsglang:num_queue_reqs{} 0\nsglang:time_to_first_token_seconds_count{zhurong_scope="test-scope"} 5\nsglang:time_to_first_token_seconds_count{zhurong_scope=""} 7\nsglang:time_to_first_token_seconds_count{zhurong_scope="another"} 2'
        t = telemetry(text, "test-scope")
        self.assertEqual(t["real_first"], 9)
        self.assertEqual(t["own_first"], 5)

    def test_absent_and_nonfinite_metrics_fail_closed(self):
        for text in ["", "sglang:num_running_reqs{} NaN"]:
            with self.assertRaises(ValueError):
                telemetry(text, "test-scope")


if __name__ == "__main__":
    unittest.main()
