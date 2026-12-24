"""Single-stream SPF adapter using custom first-token labels."""

import json
import time
from urllib.request import Request

import zhurong_worker as w
from http_guard import BACKEND_ERRORS, load_counts
from spf_guard import NativeObserver, telemetry


class ActiveRequests(w.ActiveRequests):
    def __init__(self, scope):
        super().__init__()
        self.observer = NativeObserver(scope, w.RID_PREFIX)

    def register(self, rid):
        with self.observer.lock:
            event = super().register(rid)
            self.observer.register(rid)
            return event

    def discard(self, rid):
        with self.observer.lock:
            if self.requests[rid].is_set():
                self.observer.completed.discard(rid)
            super().discard(rid)
            self.observer.finish(rid)


def stream(active, endpoint, model, profile, rid, cancelled):
    started = time.monotonic()
    observer = active.observer
    payload = w.make_payload(model, profile, stream=True, rid=rid)
    payload.pop("priority")
    request = Request(
        endpoint.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={
            "Content-Type": "application/json",
            "x-custom-labels": json.dumps({"zhurong_scope": observer.scope}),
        },
        method="POST",
    )
    try:
        with w._opener().open(request, timeout=w.REQUEST_TIMEOUT) as response:
            status = response.status
            complete = False
            progress = False
            while not cancelled.is_set():
                line = response.readline()
                if not line:
                    break
                if line.strip() == b"data: [DONE]":
                    complete = progress
                    break
                if line.startswith(b"data:"):
                    data = json.loads(line[5:])
                    if "error" in data:
                        break
                    if any(
                        (c.get("delta") or {}).get("content")
                        or (c.get("delta") or {}).get("reasoning_content")
                        for c in data.get("choices", [])
                    ):
                        observer.progress(rid)
                        progress = True
            was_cancelled = cancelled.is_set()
            if w.http_status_ok(status) and complete and not was_cancelled:
                observer.complete(rid)
            return (
                w.http_status_ok(status) and complete and not was_cancelled,
                time.monotonic() - started,
                "cancelled"
                if was_cancelled
                else (f"http_{status}" if complete else "incomplete_stream"),
                was_cancelled,
            )
    except BACKEND_ERRORS as exc:
        was_cancelled = cancelled.is_set()
        return (
            False,
            time.monotonic() - started,
            "cancelled" if was_cancelled else type(exc).__name__,
            was_cancelled,
        )


def sample(scope):
    base = w.API_ENDPOINT.rstrip("/")
    _, text = w.http_text(base + "/metrics", timeout=0.7)
    _, data = w.http_json(base + "/v1/loads", timeout=0.7)
    running, queued = load_counts(data)
    extra = telemetry(text, scope)
    extra["running"] = max(running, extra["running"])
    extra["queued"] = max(queued, extra["queued"])
    return extra


def controller(running, policy, control, active):
    observer = active.observer
    gate = control.gate
    observer.on_boundary = lambda: control.update(0, "owned_boundary", w.MetricsSnapshot(ok=False))
    while running.is_set():
        with observer.lock:
            generation = observer.generation
            start, epoch = time.monotonic(), gate.epoch
        try:
            extra = sample(observer.scope)
        except BACKEND_ERRORS:
            extra = None
        with observer.lock:
            if generation != observer.generation:
                continue
            observed = observer.observe({"ok": extra is not None}, extra)
            hold = observed.pop("hold_idle", False)
            abort = gate.observe(start, epoch, w.MetricsSnapshot(**observed), hold)
        if abort:
            active.abort_all()
        time.sleep(max(0, start + 0.5 - time.monotonic()))
