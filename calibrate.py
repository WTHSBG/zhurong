#!/usr/bin/env python3
"""Calibrate adaptive stress profiles against cluster GPU utilization."""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
from pathlib import Path
from typing import Any

from zhurong_worker import (
    API_ENDPOINT,
    EXPECTED_GPU_COUNT,
    BASE,
    CALIBRATION_PATH,
    GPU_HOSTS,
    aggregate_gpu_samples,
    atomic_write_json,
    collect_gpu_samples,
    http_status_ok,
    make_payload,
    model_id_of,
    _opener,
)

TARGET_GPU_UTIL = 90
SAMPLE_INTERVAL = 5
REQUIRED_SAMPLES = 24
WARMUP_SECONDS = 30
MAX_MEASURE_SECONDS = 125

PROFILES = [
    {"concurrency": 1, "input_tokens": 0, "max_tokens": 2048},
    {"concurrency": 2, "input_tokens": 8192, "max_tokens": 2048},
    {"concurrency": 4, "input_tokens": 8192, "max_tokens": 3072},
    {"concurrency": 6, "input_tokens": 32768, "max_tokens": 4096},
    {"concurrency": 8, "input_tokens": 32768, "max_tokens": 4096},
    {"concurrency": 8, "input_tokens": 65536, "max_tokens": 4096},
    {"concurrency": 8, "input_tokens": 131072, "max_tokens": 4096},
    {"concurrency": 8, "input_tokens": 131072, "max_tokens": 16384},
    {"concurrency": 8, "input_tokens": 262144, "max_tokens": 16384},
]


def warmup_seconds(profile: dict[str, int]) -> int:
    """Allow long prefills to finish their synchronized transition."""
    return 60 if int(profile.get("input_tokens", 0)) >= 262144 else WARMUP_SECONDS


def is_saturated(
    gpu_samples: list[int],
    errors: int,
    total: int,
    target: int = TARGET_GPU_UTIL,
    required_samples: int = REQUIRED_SAMPLES,
) -> bool:
    """Return whether the full rolling window meets the saturation contract."""
    if len(gpu_samples) < required_samples:
        return False
    window = gpu_samples[-required_samples:]
    error_rate = errors / total if total else 0.0
    return all(value >= target for value in window) and error_rate < 0.01


def build_intensity_levels(
    measured: list[dict[str, Any]], saturated_index: int
) -> dict[int, dict[str, int]]:
    """Map ten intensity levels across measured profiles."""
    if not measured:
        raise ValueError("measured profiles are required")
    end = max(0, min(int(saturated_index), len(measured) - 1))
    levels: dict[int, dict[str, int]] = {}
    for level in range(1, 11):
        index = round((level - 1) * end / 9) if end else 0
        source = measured[index]
        levels[level] = {
            "concurrency": min(8, max(1, int(source["concurrency"]))),
            "input_tokens": max(0, int(source["input_tokens"])),
            "max_tokens": max(1, int(source["max_tokens"])),
        }
    return levels


class CalibrationStats:
    """Thread-safe accepted/error counters."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.accepted = 0
        self.errors = 0
        self.last_error = ""

    def mark_accepted(self) -> None:
        with self.lock:
            self.accepted += 1

    def mark_error(self, reason: str) -> None:
        with self.lock:
            self.errors += 1
            self.last_error = reason

    def snapshot(self) -> tuple[int, int, str]:
        with self.lock:
            return self.accepted, self.errors, self.last_error


def stream_load(
    running: threading.Event,
    model: str,
    profile: dict[str, int],
    stats: CalibrationStats,
) -> None:
    """Issue streaming requests and close them promptly when a profile ends."""
    url = API_ENDPOINT.rstrip("/") + "/v1/chat/completions"
    while running.is_set():
        payload = make_payload(model, profile, stream=True)
        request = __import__("urllib.request").request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _opener().open(request, timeout=600) as response:
                if not http_status_ok(response.status):
                    stats.mark_error(f"http_{response.status}")
                    continue
                stats.mark_accepted()
                while running.is_set():
                    line = response.readline()
                    if not line:
                        break
        except urllib.error.HTTPError as exc:
            stats.mark_error(f"http_{exc.code}")
        except Exception as exc:
            if running.is_set():
                stats.mark_error(type(exc).__name__)


def run_profile(index: int, profile: dict[str, int], model: str) -> dict[str, Any]:
    """Run and measure one calibration profile."""
    running = threading.Event()
    running.set()
    stats = CalibrationStats()
    threads = [
        threading.Thread(
            target=stream_load,
            args=(running, model, profile, stats),
            daemon=True,
            name=f"calibration-{index}-{worker}",
        )
        for worker in range(profile["concurrency"])
    ]
    for thread in threads:
        thread.start()

    print(f"profile {index + 1}/{len(PROFILES)} start {profile}", flush=True)
    started = time.monotonic()
    samples: list[int] = []
    node_samples: list[dict[str, Any]] = []
    saturated = False
    try:
        profile_warmup = warmup_seconds(profile)
        while time.monotonic() - started < profile_warmup:
            time.sleep(1)
        measured_at = time.monotonic()
        next_sample_at = measured_at
        deadline = measured_at + MAX_MEASURE_SECONDS
        while time.monotonic() < deadline:
            delay = next_sample_at - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            gpu = aggregate_gpu_samples(collect_gpu_samples())
            next_sample_at += SAMPLE_INTERVAL
            avg = gpu["avg_gpu_util"]
            accepted, errors, last_error = stats.snapshot()
            elapsed = round(time.monotonic() - measured_at)
            if avg is not None:
                samples.append(int(avg))
            node_samples.append({"elapsed_s": elapsed, "gpu": gpu})
            print(
                f"  t={elapsed:3d}s gpu={avg}% cards={gpu['gpu_count']}/{EXPECTED_GPU_COUNT} "
                f"accepted={accepted} errors={errors}",
                flush=True,
            )
            if is_saturated(samples, errors, accepted + errors):
                saturated = True
                break
            if len(samples) >= 6 and max(samples[-6:]) < 80:
                break
            if accepted + errors >= 20 and errors / (accepted + errors) >= 0.01:
                break
    finally:
        running.clear()
        for thread in threads:
            thread.join(timeout=10)

    accepted, errors, last_error = stats.snapshot()
    result = dict(profile)
    result.update(
        {
            "samples": samples,
            "avg_gpu_util": round(sum(samples) / len(samples)) if samples else None,
            "min_gpu_util": min(samples) if samples else None,
            "max_gpu_util": max(samples) if samples else None,
            "accepted_requests": accepted,
            "errors": errors,
            "error_rate": round(errors / (accepted + errors), 4) if accepted + errors else 0.0,
            "last_error": last_error or None,
            "saturated": saturated,
            "node_samples": node_samples,
        }
    )
    return result


def main() -> int:
    """Run the calibration ladder and persist generated levels."""
    model = model_id_of()
    resume = "--resume" in sys.argv[1:]
    measured: list[dict[str, Any]] = []
    if resume and CALIBRATION_PATH.exists():
        try:
            previous = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
            for index, item in enumerate(previous.get("measured_profiles") or []):
                if index >= len(PROFILES):
                    break
                expected = PROFILES[index]
                if all(int(item.get(key, -1)) == expected[key] for key in ("concurrency", "input_tokens", "max_tokens")):
                    measured.append(item)
                else:
                    break
        except (OSError, ValueError, TypeError):
            measured = []
    saturated_index: int | None = next(
        (index for index, item in enumerate(measured) if item.get("saturated")), None
    )
    started_at = time.strftime("%F %T")
    print(
        f"calibration start endpoint={API_ENDPOINT} model={model} "
        f"nodes={len(GPU_HOSTS)} target={TARGET_GPU_UTIL}%",
        flush=True,
    )
    if measured:
        print(f"resuming after {len(measured)} measured profiles", flush=True)
    for index in range(len(measured), len(PROFILES)):
        if saturated_index is not None:
            break
        profile = PROFILES[index]
        result = run_profile(index, profile, model)
        measured.append(result)
        checkpoint = {
            "target": "sglang",
            "endpoint": API_ENDPOINT,
            "model": model,
            "started_at": started_at,
            "updated_at": time.strftime("%F %T"),
            "complete": False,
            "saturated": False,
            "measured_profiles": measured,
        }
        atomic_write_json(CALIBRATION_PATH, checkpoint)
        if result["saturated"]:
            saturated_index = index
            break

    selected_index = saturated_index if saturated_index is not None else len(measured) - 1
    levels = build_intensity_levels(measured, selected_index)
    output = {
        "target": "sglang",
        "endpoint": API_ENDPOINT,
        "model": model,
        "started_at": started_at,
        "completed_at": time.strftime("%F %T"),
        "complete": True,
        "saturated": saturated_index is not None,
        "target_gpu_util": TARGET_GPU_UTIL,
        "required_duration_s": REQUIRED_SAMPLES * SAMPLE_INTERVAL,
        "selected_profile_index": selected_index,
        "measured_profiles": measured,
        "intensity_levels": {str(key): value for key, value in levels.items()},
    }
    atomic_write_json(CALIBRATION_PATH, output)
    selected = measured[selected_index]
    print(
        f"calibration complete saturated={output['saturated']} "
        f"selected={selected} path={CALIBRATION_PATH}",
        flush=True,
    )
    return 0 if saturated_index is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
