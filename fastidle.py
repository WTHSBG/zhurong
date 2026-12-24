"""A short-lived single-stream permit. No network I/O under the policy lock."""

import json
import os
import re
import threading
import time
from functools import partial
from pathlib import Path

CLOCK = time.monotonic
LEASE = 0.90


class Gate:
    def __init__(self, w, running, policy, control, active, clock=CLOCK):
        self.w, self.running, self.policy, self.ctrl, self.active = (
            w,
            running,
            policy,
            control,
            active,
        )
        self.clock = clock
        self.lock = threading.RLock()
        self.last = None
        self.epoch = 0
        self.pending = False
        self.failed = False
        self.update = control.update
        self.profile = control.profile_for_worker
        self.cancel = w.abort_request
        self.counts = {
            "stale": 0,
            "abort_ok": 0,
            "abort_fail": 0,
            "sent": 0,
            "clean": 0,
            "errors": 0,
        }
        self.events = []

    def event(self, kind, **fields):
        self.events.append(dict(kind=kind, ts=time.time(), **fields))
        self.events = self.events[-50:]

    def block(self, why):
        self.epoch += 1
        self.last = None
        self.policy.idle_since = None
        self.update(0, why, self.w.MetricsSnapshot(ok=False, error=why))

    def assignment(self, index):
        with self.lock:
            if (
                index
                or not self.running.is_set()
                or self.pending
                or self.failed
                or self.last is None
                or self.clock() - self.last >= LEASE
            ):
                return None
            return self.profile(index)

    def abort(self, endpoint=None):
        # Capture the exact local registration, not a prefix or a backend list.
        if endpoint is not None and endpoint != self.w.API_ENDPOINT:
            return 0
        with self.lock:
            if self.pending:
                return 0
            with self.active.lock:
                pairs = list(self.active.requests.items())
            if not pairs:
                return 0
            rid, flag = pairs[0]
            prefix = re.escape(self.w.RID_PREFIX + str(os.getpid()) + "-0-")
            if len(pairs) != 1 or not re.fullmatch(prefix + "[0-9a-f]{32}", rid):
                self.block("registration_error")
                self.failed = True
                return 0
            if flag.is_set():
                return 0
            self.pending = True
            self.block("yielding")
            start = self.clock()
            flag.set()
        ok = False
        try:
            ok = bool(self.cancel(self.w.API_ENDPOINT, rid))
        finally:
            with self.lock:
                self.pending = False
                self.counts["abort_ok" if ok else "abort_fail"] += 1
                self.event("cancel", ok=ok, seconds=round(self.clock() - start, 4))
                self.failed = not ok
                self.block("draining" if ok else "cancel_failed")
        return int(ok)

    def expire(self):
        with self.lock:
            if self.last is None or self.clock() - self.last < LEASE:
                return
            self.counts["stale"] += 1
            self.block("stale")
        self.abort()

    def watchdog(self):
        while self.running.is_set():
            self.expire()
            time.sleep(0.04)

    def observe(self, start, epoch, metrics, hold=False):
        with self.lock:
            now = self.clock()
            if (
                not self.running.is_set()
                or epoch != self.epoch
                or now - start >= LEASE
                or (self.last is not None and now - self.last >= LEASE)
            ):
                self.block("expired_sample")
                return True
            if self.pending:
                self.block("yielding")
                return False
            if self.failed:
                # Failed HTTP is not evidence that backend work ended.
                if (
                    not metrics.ok
                    or hold
                    or metrics.real_total
                    or metrics.burner_running
                    or metrics.burner_queued
                    or self.active.count()
                ):
                    self.block("cancel_failed")
                    return False
                self.failed = False
                self.block("drained")
            self.last = start
            if hold and metrics.ok and not metrics.real_total:
                self.update(0, "owned_transition", metrics)
                return False
            level = self.policy.observe(metrics, now=now)
            self.update(level, self.policy.mode, metrics)
            return not level and self.active.count() > 0

    def emit(self):
        path = Path(__file__).with_name("status.json")
        history = path.with_name("events.jsonl")
        while self.running.is_set():
            with self.lock:
                state = {
                    "pid": os.getpid(),
                    "controller": self.ctrl.snapshot(),
                    "counters": self.counts.copy(),
                }
                events, self.events = self.events, []
            try:
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(state))
                tmp.replace(path)
                if events:
                    if history.exists() and history.stat().st_size > 4_000_000:
                        history.replace(history.with_suffix(".prev"))
                    with history.open("a") as f:
                        for event in events:
                            f.write(json.dumps(event) + "\n")
            except OSError:
                print("fastidle audit unavailable", flush=True)
            time.sleep(0.25)

    def wrap(self, stream):
        def issue(endpoint, model, profile, rid, cancelled):
            with self.lock:
                if cancelled.is_set() or self.assignment(0) is None:
                    return False, 0, "revoked", True
                self.counts["sent"] += 1
                self.event("start", idle=round(self.clock() - self.policy.idle_since, 3))
            result = stream(endpoint, model, profile, rid, cancelled)
            with self.lock:
                if result[0]:
                    self.counts["clean"] += 1
                elif not result[3]:
                    self.counts["errors"] += 1
                self.event("end", clean=result[0], cancelled=result[3])
            return result

        self.ctrl.profile_for_worker = self.assignment
        self.active.abort_all = self.abort
        for fn in (self.watchdog, self.emit):
            threading.Thread(target=fn, daemon=True).start()
        return issue


class FastIdle:
    """Opt-in adapter for a single directly connected SPF replica."""

    def __init__(self, mode):
        import http_guard
        import label_stream
        import zhurong_worker as w

        if mode not in ("http", "labels"):
            raise ValueError("expected http or labels")
        self.w = w
        self.grace = float(os.getenv("ZHURONG_IDLE_GRACE", "1"))
        if self.grace not in (1, 3) or float(os.getenv("ZHURONG_METRICS_INTERVAL", ".5")) != 0.5:
            raise ValueError("fast idle requires 1s/3s grace and 0.5s polling")
        _, info = w.http_json(w.API_ENDPOINT.rstrip("/") + "/get_server_info")
        args = info.get("server_args", info)
        if (
            args.get("enable_metrics") is not True
            or args.get("schedule_policy") != "shortest-prefill-first"
            or args.get("enable_priority_scheduling") is not False
        ):
            raise ValueError("expected SPF with metrics and without native priority")
        if mode == "labels":
            scope = os.environ["ZHURONG_NATIVE_SCOPE"].strip()
            if (
                not scope
                or args.get("tokenizer_metrics_custom_labels_header") != "x-custom-labels"
                or "zhurong_scope"
                not in (args.get("tokenizer_metrics_allowed_custom_labels") or [])
            ):
                raise ValueError("custom metric label not enabled")
            label_stream.sample(scope)
            self.active = label_stream.ActiveRequests(scope)
            self.adapter = label_stream
        else:
            http_guard.sample()
            self.active = http_guard.Owned()
            self.adapter = http_guard

    def attach(self, running, control):
        policy = self.w.AdaptivePolicy(1, idle_grace=self.grace)
        self.active.control = control
        gate = Gate(self.w, running, policy, control, self.active)
        control.gate = gate
        stream = gate.wrap(partial(self.adapter.stream, self.active))
        return self.active, policy, stream, self.adapter.controller
