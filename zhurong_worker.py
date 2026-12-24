#!/usr/bin/env python3
"""Adaptive low-priority GPU stress worker for an SGLang cluster."""

from __future__ import annotations

import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parent


def parse_gpu_hosts(value: str) -> list[str]:
    """Parse a comma-separated host list, defaulting to the local machine."""
    hosts = [item.strip() for item in value.split(",") if item.strip()]
    return hosts or ["localhost"]


API_ENDPOINT = os.environ.get("ZHURONG_API_ENDPOINT", "http://127.0.0.1:30000")
MODEL_FALLBACK = os.environ.get("ZHURONG_MODEL", "MODEL")
GPU_HOSTS = parse_gpu_hosts(os.environ.get("ZHURONG_GPU_HOSTS", "localhost"))
EXPECTED_GPU_COUNT = max(
    1,
    int(os.environ.get("ZHURONG_EXPECTED_GPU_COUNT", str(len(GPU_HOSTS) * 8))),
)
CALIBRATION_PATH = BASE / "calibration.json"
STATE_PATH = BASE / "state.json"
STATUS_PATH = BASE / "status.txt"
PID_PATH = BASE / "zhurong.pid"
STOP_FLAG = BASE / "stop.flag"
LOG_PATH = BASE / "zhurong.log"
STATE_INTERVAL = 30
REQUEST_TIMEOUT = 600
BURNER_PRIORITY = -100
RID_PREFIX = "zhurong-"
REAL_DEFAULT_PRIORITY = 0
METRICS_INTERVAL = float(os.environ.get("ZHURONG_METRICS_INTERVAL", "1"))
IDLE_GRACE = float(os.environ.get("ZHURONG_IDLE_GRACE", "60"))
RAMP_INTERVAL = float(os.environ.get("ZHURONG_RAMP_INTERVAL", "15"))

SHORT_PROMPTS = [
    "请写一篇结构完整的长篇技术综述，持续展开细节，不要提前结束。",
    "请详细推导大型语言模型的训练与推理过程，尽可能完整地展开。",
    "请创作一部长篇科幻小说，保持连贯并持续生成丰富细节。",
]


@dataclass(frozen=True)
class MetricsSnapshot:
    """Request load split between real traffic and ZhuRong traffic."""

    ok: bool
    real_running: int = 0
    real_queued: int = 0
    burner_running: int = 0
    burner_queued: int = 0
    error: str = ""

    @property
    def real_total(self) -> int:
        return self.real_running + self.real_queued


def ramp_levels(max_intensity: int) -> list[int]:
    """Return monotonic ramp stages capped by the requested intensity."""
    maximum = max(1, min(10, int(max_intensity)))
    return sorted({level for level in (1, 3, 5, 7, maximum) if level <= maximum})


def needs_abort(desired_intensity: int, active_count: int) -> bool:
    """Return whether yield mode still has late-arriving burner requests."""
    return desired_intensity == 0 and active_count > 0


class AdaptivePolicy:
    """Fail-closed idle/cooldown/ramp policy driven by SGLang metrics."""

    def __init__(
        self,
        max_intensity: int,
        idle_grace: float = IDLE_GRACE,
        ramp_interval: float = RAMP_INTERVAL,
    ) -> None:
        self.max_intensity = max(1, min(10, int(max_intensity)))
        self.idle_grace = max(0.0, float(idle_grace))
        self.ramp_interval = max(0.1, float(ramp_interval))
        self.idle_since: float | None = None
        self.mode = "starting"

    def observe(self, metrics: MetricsSnapshot, now: float | None = None) -> int:
        """Return desired intensity for the latest scheduler snapshot."""
        timestamp = time.monotonic() if now is None else float(now)
        if not metrics.ok:
            self.idle_since = None
            self.mode = "metrics_error"
            return 0
        if metrics.real_total > 0:
            self.idle_since = None
            self.mode = "real_busy"
            return 0
        if self.idle_since is None:
            self.idle_since = timestamp
        idle_for = max(0.0, timestamp - self.idle_since)
        if idle_for < self.idle_grace:
            self.mode = "cooldown"
            return 0
        stages = ramp_levels(self.max_intensity)
        stage = min(int((idle_for - self.idle_grace) / self.ramp_interval), len(stages) - 1)
        self.mode = "bake" if stage == len(stages) - 1 else "ramp"
        return stages[stage]


def fallback_levels() -> dict[int, dict[str, int]]:
    """Return conservative profiles used before calibration."""
    raw = [
        (1, 0, 2048),
        (2, 0, 2048),
        (2, 8192, 2048),
        (3, 8192, 2048),
        (4, 8192, 3072),
        (4, 32768, 3072),
        (6, 32768, 4096),
        (8, 32768, 4096),
        (8, 65536, 4096),
        (8, 131072, 4096),
    ]
    return {
        index: {
            "concurrency": concurrency,
            "input_tokens": input_tokens,
            "max_tokens": max_tokens,
        }
        for index, (concurrency, input_tokens, max_tokens) in enumerate(raw, 1)
    }


def load_calibrated_levels(path: Path = CALIBRATION_PATH) -> tuple[dict[int, dict[str, int]], str]:
    """Load calibrated profiles, falling back to built-ins."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        raw = data.get("intensity_levels") or {}
        levels = {
            int(key): {
                "concurrency": min(8, max(1, int(value["concurrency"]))),
                "input_tokens": max(0, int(value["input_tokens"])),
                "max_tokens": max(1, int(value["max_tokens"])),
            }
            for key, value in raw.items()
            if 1 <= int(key) <= 10
        }
        if set(levels) == set(range(1, 11)):
            return levels, "calibration"
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return fallback_levels(), "fallback"


def profile_for_intensity(
    level: int, levels: dict[int, dict[str, int]] | None = None
) -> dict[str, int]:
    """Clamp an intensity and return a copy of its profile."""
    level = max(1, min(10, int(level)))
    source = levels if levels is not None else load_calibrated_levels()[0]
    value = source.get(level) or source.get(str(level))  # type: ignore[arg-type]
    if value is None:
        value = fallback_levels()[level]
    profile = dict(value)
    profile["concurrency"] = min(8, max(1, int(profile["concurrency"])))
    return profile


def parse_gpu_output(text: str) -> list[int]:
    """Parse nvidia-smi utilization output."""
    values: list[int] = []
    for line in text.splitlines():
        try:
            value = int(line.strip())
        except ValueError:
            continue
        if 0 <= value <= 100:
            values.append(value)
    return values


def aggregate_gpu_samples(samples: dict[str, list[int]]) -> dict[str, Any]:
    """Aggregate per-node GPU samples."""
    nodes: dict[str, dict[str, Any]] = {}
    all_values: list[int] = []
    for host, values in samples.items():
        valid = [int(value) for value in values if 0 <= int(value) <= 100]
        nodes[host] = {
            "gpu_count": len(valid),
            "avg_gpu_util": round(sum(valid) / len(valid)) if valid else None,
            "gpu_util": valid,
        }
        all_values.extend(valid)
    return {
        "gpu_count": len(all_values),
        "avg_gpu_util": round(sum(all_values) / len(all_values)) if all_values else None,
        "min_gpu_util": min(all_values) if all_values else None,
        "max_gpu_util": max(all_values) if all_values else None,
        "nodes": nodes,
    }


def _sample_gpu_host(host: str) -> tuple[str, list[int]]:
    nvidia_smi = "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits"
    if host in {"localhost", "127.0.0.1", "::1"}:
        command = ["bash", "-lc", nvidia_smi]
    else:
        command = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            "-o",
            "StrictHostKeyChecking=no",
            host,
            nvidia_smi,
        ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        return host, parse_gpu_output(result.stdout) if result.returncode == 0 else []
    except (OSError, subprocess.TimeoutExpired):
        return host, []


def collect_gpu_samples(hosts: list[str] | None = None) -> dict[str, list[int]]:
    """Collect GPU utilization from all nodes in parallel."""
    targets = hosts or GPU_HOSTS
    samples: dict[str, list[int]] = {}
    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        futures = [pool.submit(_sample_gpu_host, host) for host in targets]
        for future in as_completed(futures):
            host, values = future.result()
            samples[host] = values
    return {host: samples.get(host, []) for host in targets}


def http_status_ok(status: int) -> bool:
    """Return whether an HTTP status is successful."""
    return 200 <= int(status) < 300


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_text(url: str, timeout: int = 10) -> tuple[int, str]:
    """Perform a text GET without environment proxies."""
    request = urllib.request.Request(url, method="GET")
    with _opener().open(request, timeout=timeout) as response:
        return response.status, response.read().decode("utf-8", "replace")


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 10) -> tuple[int, Any]:
    """Perform a JSON request without environment proxies."""
    if payload is None:
        request = urllib.request.Request(url, method="GET")
    else:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with _opener().open(request, timeout=timeout) as response:
        body = response.read().decode("utf-8", "replace")
        return response.status, json.loads(body)


def model_id_of(endpoint: str = API_ENDPOINT) -> str:
    """Discover the served model ID."""
    try:
        status, data = http_json(endpoint.rstrip("/") + "/v1/models", timeout=10)
        if http_status_ok(status):
            for item in data.get("data") or []:
                if item.get("id"):
                    return str(item["id"])
    except Exception:
        pass
    return MODEL_FALLBACK


_METRIC_LINE = re.compile(
    r'^sglang:(num_running_reqs|num_queue_reqs)\{([^}]*)\}\s+(-?(?:\d+(?:\.\d*)?|\.\d+))$'
)
_LABEL = re.compile(r'(\w+)="((?:\\.|[^"\\])*)"')


def parse_sglang_metrics(text: str) -> MetricsSnapshot:
    """Parse scheduler gauges and classify every non-burner priority as real."""
    found: set[str] = set()
    counts = {
        "real_running": 0,
        "real_queued": 0,
        "burner_running": 0,
        "burner_queued": 0,
    }
    for raw_line in text.splitlines():
        match = _METRIC_LINE.match(raw_line.strip())
        if not match:
            continue
        metric, raw_labels, raw_value = match.groups()
        found.add(metric)
        labels = {key: value for key, value in _LABEL.findall(raw_labels)}
        priority = labels.get("priority")
        if priority == "":
            continue
        value = max(0, round(float(raw_value)))
        side = "burner" if priority == str(BURNER_PRIORITY) else "real"
        queue = "running" if metric == "num_running_reqs" else "queued"
        counts[f"{side}_{queue}"] += value
    if found != {"num_running_reqs", "num_queue_reqs"}:
        return MetricsSnapshot(ok=False, error="missing_scheduler_gauges")
    return MetricsSnapshot(ok=True, **counts)


def fetch_sglang_metrics(endpoint: str = API_ENDPOINT) -> MetricsSnapshot:
    """Fetch and parse SGLang metrics, yielding on every failure."""
    try:
        status, body = http_text(endpoint.rstrip("/") + "/metrics", timeout=5)
        if not http_status_ok(status):
            return MetricsSnapshot(ok=False, error=f"http_{status}")
        return parse_sglang_metrics(body)
    except urllib.error.HTTPError as exc:
        return MetricsSnapshot(ok=False, error=f"http_{exc.code}")
    except Exception as exc:
        return MetricsSnapshot(ok=False, error=type(exc).__name__)


def make_prompt(input_tokens: int) -> str:
    """Build an approximately sized prompt without external tokenizers."""
    prefix = random.choice(SHORT_PROMPTS)
    if input_tokens <= 0:
        return prefix
    return prefix + "\n以下为需要分析的压力测试上下文：\n" + ("测" * input_tokens)


def make_payload(
    model: str,
    profile: dict[str, int],
    stream: bool = False,
    rid: str | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-compatible chat completion payload."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": make_prompt(profile["input_tokens"])}],
        "max_tokens": profile["max_tokens"],
        "temperature": 0.9,
        "stream": stream,
        "priority": BURNER_PRIORITY,
    }
    if rid is not None:
        payload["rid"] = rid
    return payload


def fire_once(endpoint: str, model: str, profile: dict[str, int]) -> tuple[bool, float, str]:
    """Send one complete request."""
    started = time.monotonic()
    try:
        status, _ = http_json(
            endpoint.rstrip("/") + "/v1/chat/completions",
            make_payload(model, profile),
            timeout=REQUEST_TIMEOUT,
        )
        return http_status_ok(status), time.monotonic() - started, f"http_{status}"
    except urllib.error.HTTPError as exc:
        return False, time.monotonic() - started, f"http_{exc.code}"
    except Exception as exc:
        return False, time.monotonic() - started, type(exc).__name__


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically write JSON."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class RequestStats:
    """Thread-safe request counters."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.done = 0
        self.errors = 0
        self.cancelled = 0
        self.inflight = 0
        self.avg_latency = 0.0
        self.last_error = ""

    def begin(self) -> None:
        with self.lock:
            self.inflight += 1

    def finish(self, ok: bool, latency: float, reason: str, cancelled: bool = False) -> None:
        with self.lock:
            self.inflight -= 1
            self.done += 1
            if cancelled:
                self.cancelled += 1
            elif not ok:
                self.errors += 1
                self.last_error = reason
            self.avg_latency = latency if self.done == 1 else self.avg_latency * 0.8 + latency * 0.2

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "requests_done": self.done,
                "errors": self.errors,
                "cancelled": self.cancelled,
                "error_rate": round(self.errors / self.done, 4) if self.done else 0.0,
                "inflight": self.inflight,
                "avg_latency_s": round(self.avg_latency, 2) if self.done else None,
                "last_error": self.last_error or None,
            }


class DynamicControl:
    """Thread-safe desired intensity, profile, metrics, and controller mode."""

    def __init__(self, levels: dict[int, dict[str, int]]) -> None:
        self.lock = threading.Lock()
        self.levels = levels
        self.intensity = 0
        self.mode = "starting"
        self.metrics = MetricsSnapshot(ok=False, error="starting")

    def update(self, intensity: int, mode: str, metrics: MetricsSnapshot) -> int:
        with self.lock:
            previous = self.intensity
            self.intensity = max(0, min(10, int(intensity)))
            self.mode = mode
            self.metrics = metrics
            return previous

    def profile_for_worker(self, worker_index: int) -> tuple[int, dict[str, int]] | None:
        with self.lock:
            intensity = self.intensity
            if intensity <= 0:
                return None
            profile = profile_for_intensity(intensity, self.levels)
            if worker_index >= profile["concurrency"]:
                return None
            return intensity, profile

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            metrics = self.metrics
            return {
                "mode": self.mode,
                "active_intensity": self.intensity,
                "metrics_ok": metrics.ok,
                "metrics_error": metrics.error or None,
                "real_running": metrics.real_running,
                "real_queued": metrics.real_queued,
                "burner_running": metrics.burner_running,
                "burner_queued": metrics.burner_queued,
            }


class ActiveRequests:
    """Track only ZhuRong request IDs so they can be aborted safely."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: dict[str, threading.Event] = {}

    def register(self, rid: str) -> threading.Event:
        cancelled = threading.Event()
        with self.lock:
            self.requests[rid] = cancelled
        return cancelled

    def discard(self, rid: str) -> None:
        with self.lock:
            self.requests.pop(rid, None)

    def count(self) -> int:
        with self.lock:
            return len(self.requests)

    def abort_all(self, endpoint: str = API_ENDPOINT) -> int:
        with self.lock:
            items = list(self.requests.items())
        for _, cancelled in items:
            cancelled.set()
        if not items:
            return 0
        with ThreadPoolExecutor(max_workers=len(items)) as pool:
            list(pool.map(lambda item: abort_request(endpoint, item[0]), items))
        return len(items)


def abort_request(endpoint: str, rid: str) -> bool:
    """Abort one known ZhuRong request without touching other traffic."""
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/abort_request",
        data=json.dumps({"rid": rid}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _opener().open(request, timeout=5) as response:
            response.read()
            return http_status_ok(response.status)
    except Exception:
        return False


def fire_stream_once(
    endpoint: str,
    model: str,
    profile: dict[str, int],
    rid: str,
    cancelled: threading.Event,
) -> tuple[bool, float, str, bool]:
    """Run one cancellable low-priority streaming request."""
    started = time.monotonic()
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(
            make_payload(model, profile, stream=True, rid=rid),
            ensure_ascii=False,
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _opener().open(request, timeout=REQUEST_TIMEOUT) as response:
            status = response.status
            while not cancelled.is_set():
                line = response.readline()
                if not line:
                    break
            was_cancelled = cancelled.is_set()
            return (
                http_status_ok(status) and not was_cancelled,
                time.monotonic() - started,
                "cancelled" if was_cancelled else f"http_{status}",
                was_cancelled,
            )
    except urllib.error.HTTPError as exc:
        was_cancelled = cancelled.is_set()
        return False, time.monotonic() - started, f"http_{exc.code}", was_cancelled
    except Exception as exc:
        was_cancelled = cancelled.is_set()
        return False, time.monotonic() - started, type(exc).__name__, was_cancelled


def request_loop(
    running: threading.Event,
    stats: RequestStats,
    model: str,
    worker_index: int,
    control: DynamicControl,
    active: ActiveRequests,
    stream=fire_stream_once,
) -> None:
    """Issue requests only while the controller assigns this worker a slot."""
    while running.is_set():
        assignment = control.profile_for_worker(worker_index)
        if assignment is None:
            time.sleep(0.2)
            continue
        _, profile = assignment
        rid = f"{RID_PREFIX}{os.getpid()}-{worker_index}-{uuid.uuid4().hex}"
        cancelled = active.register(rid)
        if control.profile_for_worker(worker_index) is None:
            active.discard(rid)
            continue
        stats.begin()
        try:
            ok, latency, reason, was_cancelled = stream(
                API_ENDPOINT, model, profile, rid, cancelled
            )
            stats.finish(ok, latency, reason, cancelled=was_cancelled)
        finally:
            active.discard(rid)


def controller_loop(
    running: threading.Event,
    policy: AdaptivePolicy,
    control: DynamicControl,
    active: ActiveRequests,
) -> None:
    """Poll SGLang metrics and drive the fail-closed adaptive policy."""
    while running.is_set():
        metrics = fetch_sglang_metrics()
        desired = policy.observe(metrics)
        previous = control.update(desired, policy.mode, metrics)
        if needs_abort(desired, active.count()):
            aborted = active.abort_all()
            if previous > 0 or aborted > 0:
                print(
                    f"[{time.strftime('%T')}] yield mode={policy.mode} "
                    f"real={metrics.real_running}/{metrics.real_queued} aborted={aborted}",
                    flush=True,
                )
        elif desired != previous:
            print(
                f"[{time.strftime('%T')}] scale {previous}->{desired} mode={policy.mode}",
                flush=True,
            )
        deadline = time.monotonic() + METRICS_INTERVAL
        while running.is_set() and time.monotonic() < deadline:
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))


def render_status(record: dict[str, Any]) -> str:
    """Render compact human-readable status."""
    gpu = record["gpu"]
    request = record["requests"]
    profile = record["profile"]
    latency = request["avg_latency_s"]
    latency_text = f"{latency}s" if latency is not None else "-"
    controller = record.get("controller") or {}
    mode = controller.get("mode", "static")
    active_intensity = controller.get("active_intensity", record["intensity"])
    lines = [
        (
            f"动态压测 mode={mode} target={record['intensity']} active={active_intensity} "
            f"source={record['profile_source']} "
            f"gpu={gpu['avg_gpu_util']}% cards={gpu['gpu_count']}/{record.get('expected_gpu_count', EXPECTED_GPU_COUNT)} "
            f"concurrency={profile['concurrency']} input≈{profile['input_tokens']} "
            f"max_tokens={profile['max_tokens']} done={request['requests_done']} "
            f"err={request['errors']} cancelled={request.get('cancelled', 0)} lat={latency_text}"
        )
    ]
    if controller:
        lines.append(
            "  scheduler "
            f"metrics_ok={controller['metrics_ok']} "
            f"real={controller['real_running']}/{controller['real_queued']} "
            f"burner={controller['burner_running']}/{controller['burner_queued']} "
            f"error={controller['metrics_error']}"
        )
    for host in GPU_HOSTS:
        node = gpu["nodes"].get(host, {})
        lines.append(
            f"  {host} gpu={node.get('avg_gpu_util')}% "
            f"cards={node.get('gpu_count', 0)} values={node.get('gpu_util', [])}"
        )
    return "\n".join(lines) + "\n"


def state_loop(
    running: threading.Event,
    stats: RequestStats,
    model: str,
    levels: dict[int, dict[str, int]],
    control: DynamicControl,
    intensity: int,
    profile_source: str,
    started_at: str,
) -> None:
    """Collect GPU state and write status until stopped."""
    while running.is_set():
        gpu = aggregate_gpu_samples(collect_gpu_samples())
        controller = control.snapshot()
        active_intensity = controller["active_intensity"]
        profile = (
            profile_for_intensity(active_intensity, levels)
            if active_intensity > 0
            else {"concurrency": 0, "input_tokens": 0, "max_tokens": 0}
        )
        record = {
            "zhurong": True,
            "target": "sglang",
            "pid": os.getpid(),
            "started_at": started_at,
            "updated_at": time.strftime("%F %T"),
            "intensity": intensity,
            "profile_source": profile_source,
            "endpoint": API_ENDPOINT,
            "model": model,
            "profile": profile,
            "expected_gpu_count": EXPECTED_GPU_COUNT,
            "controller": controller,
            "requests": stats.snapshot(),
            "gpu": gpu,
        }
        atomic_write_json(STATE_PATH, record)
        STATUS_PATH.write_text(render_status(record), encoding="utf-8")
        deadline = time.monotonic() + STATE_INTERVAL
        while running.is_set() and time.monotonic() < deadline:
            time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))


def main(argv: list[str] | None = None, *, adapter=None) -> int:
    """Run the persistent Kimi-K3 stress worker."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        intensity = int(arguments[0]) if arguments else 7
    except ValueError:
        print("usage: zhurong_worker.py [intensity 1-10]", file=sys.stderr)
        return 2
    if not 1 <= intensity <= 10:
        print("intensity must be 1-10", file=sys.stderr)
        return 2

    levels, profile_source = load_calibrated_levels()
    if adapter is not None:
        if intensity != 1:
            raise ValueError("fast idle requires intensity 1")
        levels, profile_source = fallback_levels(), "fastidle"
    maximum_profile = profile_for_intensity(intensity, levels)
    model = model_id_of()
    running = threading.Event()
    running.set()
    stats = RequestStats()
    control = DynamicControl(levels)
    if adapter is None:
        active = ActiveRequests()
        policy = AdaptivePolicy(intensity)
        stream, controller_fn = fire_stream_once, controller_loop
    else:
        active, policy, stream, controller_fn = adapter.attach(running, control)
    started_at = time.strftime("%F %T")
    STOP_FLAG.unlink(missing_ok=True)
    PID_PATH.write_text(str(os.getpid()), encoding="utf-8")

    def stop_handler(*_: Any) -> None:
        running.clear()

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)

    workers = [
        threading.Thread(
            target=request_loop,
            args=(running, stats, model, index, control, active, stream),
            daemon=True,
            name=f"request-{index}",
        )
        for index in range(1 if adapter else 8)
    ]
    for thread in workers:
        thread.start()
    controller = threading.Thread(
        target=controller_fn,
        args=(running, policy, control, active),
        daemon=True,
        name="dynamic-controller",
    )
    controller.start()
    writer = threading.Thread(
        target=state_loop,
        args=(
            running,
            stats,
            model,
            levels,
            control,
            intensity,
            profile_source,
            started_at,
        ),
        daemon=True,
        name="state-writer",
    )
    writer.start()
    print(
        f"[{time.strftime('%T')}] started target=sglang intensity={intensity} "
        f"max_profile={maximum_profile} source={profile_source} model={model} "
        f"priority={BURNER_PRIORITY if adapter is None else 'SPF'} "
        f"idle_grace={policy.idle_grace}s ramp={RAMP_INTERVAL}s",
        flush=True,
    )
    try:
        while running.is_set():
            if STOP_FLAG.exists():
                running.clear()
                break
            time.sleep(1)
    finally:
        running.clear()
        active.abort_all()
        for thread in workers:
            thread.join(timeout=3)
        controller.join(timeout=3)
        writer.join(timeout=3)
        STATE_PATH.unlink(missing_ok=True)
        PID_PATH.unlink(missing_ok=True)
        STOP_FLAG.unlink(missing_ok=True)
        STATUS_PATH.write_text(f"未压测 stopped_at={time.strftime('%F %T')}\n", encoding="utf-8")
        print(f"[{time.strftime('%T')}] stopped", flush=True)
    return 0


if __name__ == "__main__":
    if mode := os.getenv("ZHURONG_FAST_IDLE"):
        # Make the same worker definitions available to both optional adapters.
        sys.modules["zhurong_worker"] = sys.modules[__name__]
        from fastidle import FastIdle

        raise SystemExit(main(adapter=FastIdle(mode)))
    raise SystemExit(main())
