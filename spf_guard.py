"""Conservative, direct-backend ZhuRong observation for native SPF.

Official tokenizer custom labels identify first-token events, not priority
ordering. Any real first-token event latches busy until ALL native work drains.
Only a fresh, acknowledged, single owned stream can explain one running gauge.
Missing/reset telemetry, queues, prefill and ambiguity revoke the load permit.
A successful owned completion pauses issuance until native idle is observed,
without pretending that our own normal completion was new real traffic.
No network calls or request cancellation live here.
"""

import math
import re
import threading
import time

LABEL = "zhurong_scope"
LINE = re.compile(
    r"^(sglang:(?:num_running_reqs|num_queue_reqs|time_to_first_token_seconds_count))(?:\{(.*)\})?\s+([^ ]+)"
)
LABELS = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def telemetry(text, scope):
    totals = {"running": 0, "queued": 0, "real_first": 0, "own_first": 0}
    found = set()
    real_seen = False
    own_seen = False
    for line in text.splitlines():
        match = LINE.match(line)
        if not match:
            continue
        name, raw, value = match.groups()
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid_native_metric")
        labels = dict(LABELS.findall(raw or ""))
        if name.endswith("num_running_reqs"):
            found.add("running")
            totals["running"] += value
        elif name.endswith("num_queue_reqs"):
            found.add("queued")
            totals["queued"] += value
        else:
            if LABEL not in labels:
                raise ValueError("custom_label_missing")
            if labels[LABEL] == scope:
                totals["own_first"] += value
                own_seen = True
            else:
                totals["real_first"] += value
                real_seen = True
    if found != {"running", "queued"}:
        raise ValueError("scheduler_gauges_missing")
    if not real_seen:
        raise ValueError("real_first_token_series_missing")
    totals["own_series_seen"] = own_seen
    return totals


class NativeObserver:
    def __init__(self, scope, prefix, clock=time.monotonic):
        if not scope or not prefix:
            raise ValueError("explicit_scope_required")
        self.scope = scope
        self.prefix = prefix
        self.clock = clock
        self.lock = threading.RLock()
        self.owned = {}
        self.completed = set()
        self.generation = 0
        self.last_real = None
        self.latched = True
        self.boundary_pending = False
        self.clean_boundary = False
        self.drain_deadline = 0
        self.on_boundary = None

    def register(self, rid):
        if not rid.startswith(self.prefix):
            raise ValueError("nonowned_registration")
        with self.lock:
            self.owned[rid] = None
            self.generation += 1

    def progress(self, rid):
        with self.lock:
            if rid in self.owned:
                self.owned[rid] = self.clock()

    def complete(self, rid):
        """Only the reader of a successful, uncancelled [DONE] may call this."""
        with self.lock:
            if rid in self.owned:
                self.completed.add(rid)

    def finish(self, rid):
        with self.lock:
            if rid not in self.owned:
                return
            self.clean_boundary = (
                rid in self.completed and not self.latched and len(self.owned) == 1
            )
            self.completed.discard(rid)
            self.owned.pop(rid)
            self.generation += 1
            self.latched = True
            self.boundary_pending = True
            self.drain_deadline = self.clock() + 2
            # Serialize revocation with the controller's observe + permit update.
            if self.on_boundary:
                self.on_boundary()

    def observe(self, base, extra):
        """Return a classification dict. Caller retains policy/owned-only abort."""
        with self.lock:
            if self.boundary_pending and not self.clean_boundary:
                self.boundary_pending = False
                return {"ok": False, "error": "owned_stream_boundary_cooldown"}
            if not base.get("ok") or extra is None:
                self.latched = True
                self.clean_boundary = False
                return {"ok": False, "error": "native_observer_unavailable"}
            count = extra["real_first"]
            changed = self.last_real is not None and count != self.last_real
            self.last_real = count
            running = extra["running"]
            queued = max(extra["queued"], base.get("real_queued", 0))
            owns = len(self.owned)
            now = self.clock()
            if self.boundary_pending:
                # An owned stream is confirmed complete, but no next request
                # is allowed until native gauges/queue/prefill are all idle.
                if not changed and running == 0 and queued == 0 and owns == 0:
                    self.boundary_pending = False
                    self.clean_boundary = False
                    self.latched = False
                    return {
                        "ok": True,
                        "real_running": 0,
                        "real_queued": 0,
                        "burner_running": 0,
                        "burner_queued": 0,
                    }
                if (
                    not changed
                    and running <= 1
                    and queued == 0
                    and owns == 0
                    and now < self.drain_deadline
                ):
                    return {"ok": True, "hold_idle": True}
                self.boundary_pending = False
                self.clean_boundary = False
                self.latched = True
                return {
                    "ok": True,
                    "real_running": max(1, running),
                    "real_queued": queued,
                    "burner_running": 0,
                    "burner_queued": 0,
                }
            if changed or queued > 0 or running > 1 or owns > 1:
                self.latched = True
            # Counts changing backwards is a reset, not evidence of idle.
            if self.latched:
                if running == 0 and queued == 0 and owns == 0 and not changed:
                    self.latched = False
                    return {
                        "ok": True,
                        "real_running": 0,
                        "real_queued": 0,
                        "burner_running": 0,
                        "burner_queued": 0,
                    }
                return {
                    "ok": True,
                    "real_running": max(1, running),
                    "real_queued": queued,
                    "burner_running": 0,
                    "burner_queued": 0,
                }
            if not owns:
                if running > 0 or queued > 0:
                    self.latched = True
                return {
                    "ok": True,
                    "real_running": running,
                    "real_queued": queued,
                    "burner_running": 0,
                    "burner_queued": 0,
                }
            last = next(iter(self.owned.values()))
            if (
                owns == 1
                and running == 1
                and queued == 0
                and last is not None
                and 0 <= now - last <= 2
            ):
                return {
                    "ok": True,
                    "real_running": 0,
                    "real_queued": 0,
                    "burner_running": 1,
                    "burner_queued": 0,
                }
            # A streaming response can trail the native idle gauge slightly.
            # Pause issuance, do not reset the idle clock or abort a successful
            # stream in transit; stale/no heartbeat is still fail-closed.
            if (
                owns == 1
                and running == 0
                and queued == 0
                and last is not None
                and 0 <= now - last <= 2
            ):
                return {"ok": True, "hold_idle": True}
            self.latched = True
            return {"ok": False, "error": "owned_state_ambiguous"}
