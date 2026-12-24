"""Single-stream HTTP counter observer for native /generate."""

import json
import re
import threading
import time
from http.client import HTTPException
from urllib.request import Request

import zhurong_worker as w

BASE = w.API_ENDPOINT.rstrip("/")
PREFIX = w.RID_PREFIX
LOCK = threading.RLock()
BACKEND_ERRORS = (
    HTTPException,
    OSError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    OverflowError,
)
HTTP = re.compile(
    r'^sglang:http_requests_(total|active)\{endpoint="([^"]+)",method="POST"\} (\S+)$'
)


def sample():
    _, text = w.http_text(BASE + "/metrics", timeout=0.7)
    counts = {"total": {}, "active": {}}
    for line in text.splitlines():
        match = HTTP.match(line)
        if match:
            field, path, value = match.groups()
            n = float(value)
            if not n.is_integer() or n < 0 or path in counts[field]:
                raise ValueError("invalid_http_metrics")
            counts[field][path] = int(n)
    total, active = counts["total"], counts["active"]
    if set(total) != set(active) or "/v1/chat/completions" not in total:
        raise ValueError("missing_http_metrics")
    _, data = w.http_json(BASE + "/v1/loads", timeout=0.7)
    return total, active, *load_counts(data)


def load_counts(data):
    (row,) = data["loads"]
    running = row["num_running_reqs"]
    values = [
        running,
        row["num_active_tokens"],
        row["num_waiting_reqs"],
        row["num_waiting_uncached_tokens"],
        *row.get("queues", {}).values(),
    ]
    if not all(type(value) is int and value >= 0 for value in values):
        raise ValueError("invalid_loads")
    queued = max(
        row["num_waiting_reqs"],
        int(row["num_waiting_uncached_tokens"] > 0),
        *row.get("queues", {}).values(),
    )
    return max(running, int(row["num_active_tokens"] > 0)), queued


class Owned(w.ActiveRequests):
    rid = None
    last = None
    generation = 0
    clean = False

    def register(self, rid):
        with LOCK:
            if self.rid or not re.fullmatch(re.escape(PREFIX) + r"\d+-0-[a-f0-9]{32}", rid):
                raise ValueError("not_single_owned")
            self.rid, self.last, self.clean = rid, None, False
            self.generation += 1
            return super().register(rid)

    def discard(self, rid):
        with LOCK:
            if self.requests[rid].is_set():
                self.clean = False
            super().discard(rid)
            self.generation += 1
            self.rid = None
            self.control.update(0, "owned_boundary", w.MetricsSnapshot(ok=False))


def stream(owned, endpoint, model, profile, rid, cancelled):
    start = time.monotonic()
    payload = {
        "rid": rid,
        "stream": True,
        "text": w.make_prompt(0),
        "sampling_params": {"max_new_tokens": 2048, "temperature": 0.9, "ignore_eos": True},
    }
    req = Request(
        BASE + "/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    error = "incomplete"
    try:
        with w._opener().open(req, timeout=10) as res:
            for line in res:
                if cancelled.is_set():
                    break
                if not line.startswith(b"data:"):
                    continue
                if line.strip() == b"data: [DONE]":
                    with LOCK:
                        if owned.last is not None and not cancelled.is_set():
                            owned.clean = True
                            owned.finished = time.monotonic()
                            return True, time.monotonic() - start, "done", False
                    break
                meta = json.loads(line[5:])["meta_info"]
                if meta["id"] != rid or "error" in meta:
                    raise ValueError("stream_identity")
                if meta.get("completion_tokens", 0) > 0:
                    with LOCK:
                        owned.last = time.monotonic()
    except BACKEND_ERRORS as exc:
        error = type(exc).__name__
    return False, time.monotonic() - start, error, cancelled.is_set()


def classify(snapshot, baseline, rid, fresh):
    total, active, running, queued = snapshot
    expected = dict(baseline)
    if rid:
        expected["/generate"] = expected.get("/generate", 0) + 1
    other = sum(active.values()) - (min(1, active.get("/generate", 0)) if rid else 0)
    if total != expected or other or queued or running > int(bool(rid)) or (rid and not fresh):
        return w.MetricsSnapshot(
            ok=True, real_running=max(1, other, running - int(bool(rid))), real_queued=queued
        )
    return w.MetricsSnapshot(ok=True, burner_running=int(bool(rid)))


class FinishedTail:
    """Discount one lingering HTTP gauge, never live scheduler work."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.until = 0
        self.seen = False
        self.confirmed = False

    def arm(self, finished):
        self.reset()
        self.until = finished + 2.8

    def inspect(self, snapshot, baseline, rid, fresh, now):
        total, active, running, queued = snapshot
        expected = dict(baseline)
        if rid:
            expected["/generate"] = expected.get("/generate", 0) + 1
        n = 1 + int(bool(rid))
        if (
            now >= self.until
            or total != expected
            or queued
            or running > n - 1
            or active.get("/generate") != n
            or sum(active.values()) != n
            or (rid and (not fresh or not self.confirmed))
        ):
            self.reset()
            return snapshot, False
        if not self.seen:
            self.seen = True
            return snapshot, True
        self.confirmed = True
        live = dict(active)
        live["/generate"] -= 1
        return (total, live, running, queued), False


def controller(running, policy, control, active):
    gate = control.gate
    baseline = {}
    generation = 0
    tail = FinishedTail()
    while running.is_set():
        with LOCK:
            before = active.generation
            start, epoch = time.monotonic(), gate.epoch
        try:
            snapshot = sample()
        except BACKEND_ERRORS as exc:
            snapshot, error = None, type(exc).__name__
        with LOCK:
            if before != active.generation:
                continue
            hold = False
            if snapshot is None:
                tail.reset()
                metrics = w.MetricsSnapshot(ok=False, error=error)
            else:
                if generation != before and not active.rid:
                    if active.clean:
                        tail.arm(active.finished)
                        baseline["/generate"] = baseline.get("/generate", 0) + 1
                    else:
                        tail.reset()
                        with gate.lock:
                            policy.idle_since = None
                now = time.monotonic()
                fresh = active.last is not None and now - active.last < 1.5
                view, hold = tail.inspect(snapshot, baseline, active.rid, fresh, now)
                metrics = (
                    w.MetricsSnapshot(ok=True)
                    if hold
                    else classify(view, baseline, active.rid, fresh)
                )
                if not active.rid:
                    baseline = dict(snapshot[0])
                generation = before
            abort = gate.observe(start, epoch, metrics, hold)
        if abort:
            active.abort_all()
        time.sleep(max(0, start + 0.5 - time.monotonic()))
