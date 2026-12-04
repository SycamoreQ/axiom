#!/usr/bin/env python3
"""Reproduce the local Axiom versus vllm-mlx ten-prompt inference benchmark."""

from __future__ import annotations

import html
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import psutil


ROOT = Path(__file__).resolve().parents[1]
PRESENTATION = ROOT / "presentation"
PROMPTS_FILE = PRESENTATION / "benchmark-prompts.json"
AXIOM_PROFILE_DIR = PRESENTATION / "axiom-10-prompts"
RESULT_FILE = PRESENTATION / "ten-prompt-comparison.json"
MODEL_ID = "mlx-community/Llama-3.2-1B-Instruct-4bit"
MODEL_REVISION = "08231374eeacb049a0eade7922910865b8fce912"
MLX_SNAPSHOT = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / f"models--{MODEL_ID.replace('/', '--')}"
    / "snapshots"
    / MODEL_REVISION
)
GGUF = ROOT / "models" / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
TOKENIZER = ROOT / "testdata" / "tokenizer_llama.json"
AXIOM_BINARY = ROOT / "target" / "release" / "profile_inference"
VENV = Path(os.environ.get("AXIOM_VLLM_MLX_VENV", "/tmp/axiom-vllm-mlx-venv"))
VLLM = VENV / "bin" / "vllm-mlx"
PORT = 8877
BASE_URL = f"http://127.0.0.1:{PORT}"
MAX_TOKENS = 64
TRIALS = 3
WARMUP = 1


def load_prompts() -> list[dict[str, str]]:
    data = json.loads(PROMPTS_FILE.read_text())
    if len(data) != 10 or len({item["id"] for item in data}) != 10:
        raise ValueError("Expected exactly ten uniquely identified prompts")
    if any(not item["content"].strip() for item in data):
        raise ValueError("Every benchmark prompt must have non-empty content")
    return data


def run_axiom(prompts: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    if not AXIOM_BINARY.is_file() or not GGUF.is_file() or not TOKENIZER.is_file():
        raise FileNotFoundError("Axiom profiler, GGUF, or tokenizer file is missing")

    AXIOM_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    profiles: dict[str, dict[str, Any]] = {}
    for prompt in prompts:
        output_path = AXIOM_PROFILE_DIR / f"{prompt['id']}.json"
        command = [
            str(AXIOM_BINARY),
            str(GGUF),
            str(TOKENIZER),
            "--prompt",
            prompt["content"],
            "--max-tokens",
            str(MAX_TOKENS),
            "--temperature",
            "0",
            "--warmup",
            str(WARMUP),
            "--runs",
            str(TRIALS),
            "--json",
            str(output_path),
            "--quiet",
        ]
        completed = subprocess.run(
            command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, check=False,
        )
        if completed.returncode:
            raise RuntimeError(
                f"Axiom failed for {prompt['id']} (exit {completed.returncode}):\n"
                f"{completed.stdout[-6000:]}"
            )
        profile = json.loads(output_path.read_text())
        summary = profile.get("multi_run")
        if not summary or summary.get("num_runs") != TRIALS:
            raise ValueError(f"Axiom profile for {prompt['id']} lacks all trials")
        profiles[prompt["id"]] = profile
        print(
            f"Axiom {prompt['id']}: TTFT {summary['ttft_ms_median']:.1f} ms, "
            f"decode {summary['decode_tok_s_median']:.1f} tok/s"
        )
    return profiles


def read_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def verify_mlx_checkpoint() -> None:
    weights = MLX_SNAPSHOT / "model.safetensors"
    if not weights.is_file() or weights.stat().st_size != 695_283_921:
        raise ValueError(f"Missing or incomplete cached checkpoint: {weights}")
    import hashlib

    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != "35e396644bca888eec399f9c0f843ec7fa78b8f8c5e06841661be62b4edf96dd":
        raise ValueError(f"Checkpoint SHA-256 mismatch: {weights}")


class ProcessMonitor:
    def __init__(self, pid: int, interval_seconds: float = 0.2):
        self.root = psutil.Process(pid)
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._samples: list[dict[str, float]] = []

    def _sample(self) -> None:
        while not self._stop.is_set():
            processes = [self.root]
            try:
                processes.extend(self.root.children(recursive=True))
            except psutil.NoSuchProcess:
                pass
            rss = 0
            cpu = 0.0
            for process in processes:
                try:
                    rss += process.memory_info().rss
                    times = process.cpu_times()
                    cpu += times.user + times.system
                except psutil.NoSuchProcess:
                    continue
            self._samples.append({"rss_bytes": float(rss), "cpu_seconds": cpu})
            self._stop.wait(self.interval_seconds)

    def __enter__(self) -> "ProcessMonitor":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def summary(self) -> dict[str, Any]:
        if not self._samples:
            raise RuntimeError("No vllm-mlx process resource samples were collected")
        rss = [sample["rss_bytes"] for sample in self._samples]
        cpu = [sample["cpu_seconds"] for sample in self._samples]
        elapsed = max(self.interval_seconds, (len(self._samples) - 1) * self.interval_seconds)
        cpu_delta = max(0.0, cpu[-1] - cpu[0])
        return {
            "sample_interval_ms": self.interval_seconds * 1000,
            "sample_count": len(self._samples),
            "rss_peak_mb": max(rss) / (1024 * 1024),
            "rss_median_mb": statistics.median(rss) / (1024 * 1024),
            "cpu_seconds_delta": cpu_delta,
            "mean_cpu_cores_used": cpu_delta / elapsed,
            "sampled_wall_seconds": elapsed,
        }


def wait_for_server(process: subprocess.Popen[Any], log_path: Path) -> float:
    start = time.perf_counter()
    deadline = start + 300
    while time.perf_counter() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"vllm-mlx exited during startup; see {log_path}:\n"
                f"{log_path.read_text(errors='replace')[-6000:]}"
            )
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as response:
                if 200 <= response.status < 300:
                    return time.perf_counter() - start
        except (urllib.error.URLError, TimeoutError):
            time.sleep(1)
    raise TimeoutError(
        f"vllm-mlx did not become ready in 300 seconds; see {log_path}:\n"
        f"{log_path.read_text(errors='replace')[-6000:]}"
    )


def run_streaming_request(
    client: httpx.Client, prompt: dict[str, str]
) -> dict[str, Any]:
    formatted_prompt = (
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{prompt['content']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    body = {
        "model": MODEL_ID,
        "prompt": formatted_prompt,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "top_p": 0.9,
        "top_k": 50,
        "repetition_penalty": 1.1,
        "stream": True,
    }
    start = time.perf_counter()
    stream_events: list[dict[str, Any]] = []
    content_parts: list[str] = []
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None

    with client.stream(
        "POST", f"{BASE_URL}/v1/completions", json=body, timeout=300
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if not payload or payload == "[DONE]":
                continue
            event = json.loads(payload)
            usage = event.get("usage")
            if usage:
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                completion_tokens = usage.get("completion_tokens", completion_tokens)
            for choice in event.get("choices", []):
                event_time = time.perf_counter()
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                content = choice.get("text", "")
                stream_events.append(
                    {
                        "time_seconds": event_time,
                        "time_ms": (event_time - start) * 1000,
                        "text": content,
                        "finish_reason": choice.get("finish_reason"),
                        "has_usage": bool(usage),
                    }
                )
                if isinstance(content, str) and content:
                    content_parts.append(content)
    end = time.perf_counter()

    if prompt_tokens is None or completion_tokens is None:
        raise ValueError(f"vllm-mlx omitted token usage for prompt {prompt['id']}")
    if not stream_events or completion_tokens < 1:
        raise ValueError(f"vllm-mlx returned no generated tokens for {prompt['id']}")

    if (
        len(stream_events) == completion_tokens + 1
        and stream_events[-1]["has_usage"]
        and stream_events[-1]["finish_reason"]
        and not stream_events[-1]["text"]
    ):
        stream_events.pop()
    if len(stream_events) != completion_tokens:
        raise ValueError(
            f"vllm-mlx streamed {len(stream_events)} token events but reported "
            f"{completion_tokens} completion tokens for {prompt['id']}"
        )
    token_event_times = [event["time_seconds"] for event in stream_events]
    gaps_ms = [
        (right - left) * 1000
        for left, right in zip(token_event_times, token_event_times[1:])
    ]
    ttft_ms = (token_event_times[0] - start) * 1000
    e2e_ms = (end - start) * 1000
    chunks_match_tokens = len(token_event_times) == completion_tokens
    decode_tps = None
    if chunks_match_tokens and completion_tokens > 1:
        decode_seconds = token_event_times[-1] - token_event_times[0]
        if decode_seconds > 0:
            decode_tps = (completion_tokens - 1) / decode_seconds
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "token_event_count": len(token_event_times),
        "token_events_match_completion_tokens": chunks_match_tokens,
        "ttft_ms": ttft_ms,
        "tpot_mean_ms": statistics.mean(gaps_ms) if gaps_ms else None,
        "tpot_p50_ms": statistics.median(gaps_ms) if gaps_ms else None,
        "tpot_p90_ms": percentile(gaps_ms, 0.9) if gaps_ms else None,
        "decode_tok_s": decode_tps,
        "overall_tok_s": completion_tokens / (e2e_ms / 1000),
        "end_to_end_ms": e2e_ms,
        "finish_reason": finish_reason,
        "content": "".join(content_parts),
        "token_event_gaps_ms": gaps_ms,
        "stream_events": stream_events,
    }


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot calculate percentile of an empty series")
    index = round(fraction * (len(ordered) - 1))
    return ordered[index]


def median_or_none(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return statistics.median(present) if present else None


def run_vllm_mlx(
    prompts: list[dict[str, str]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if not VLLM.is_file():
        raise FileNotFoundError(f"vllm-mlx not installed at {VLLM}")
    verify_mlx_checkpoint()

    env = os.environ.copy()
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    log_path = Path(tempfile.gettempdir()) / "axiom-vllm-mlx-server.log"
    server_command = [
        str(VLLM),
        "serve",
        str(MLX_SNAPSHOT),
        "--served-model-name",
        MODEL_ID,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--offline",
        "--max-num-seqs",
        "1",
        "--max-tokens",
        str(MAX_TOKENS),
        "--disable-prefix-cache",
        "--stream-interval",
        "1",
        "--default-temperature",
        "0",
        "--default-top-p",
        "0.9",
        "--default-top-k",
        "50",
        "--default-repetition-penalty",
        "1.1",
    ]
    results: dict[str, list[dict[str, Any]]] = {}
    with log_path.open("w") as log_file:
        server = subprocess.Popen(
            server_command,
            cwd=ROOT,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            startup_seconds = wait_for_server(server, log_path)
            served_models = read_json(f"{BASE_URL}/v1/models")
            data = served_models.get("data") or []
            if not any(item.get("id") == MODEL_ID for item in data):
                raise ValueError(f"Unexpected vllm-mlx model list: {served_models}")

            with httpx.Client(timeout=300, trust_env=False) as client:
                with ProcessMonitor(server.pid) as monitor:
                    for prompt in prompts:
                        trials: list[dict[str, Any]] = []
                        for trial in range(WARMUP + TRIALS):
                            result = run_streaming_request(client, prompt)
                            if trial >= WARMUP:
                                result["trial"] = trial - WARMUP + 1
                                trials.append(result)
                        results[prompt["id"]] = trials
                        comparable = [
                            r["decode_tok_s"]
                            for r in trials
                            if r["decode_tok_s"] is not None
                        ]
                        rate = statistics.median(comparable) if comparable else None
                        rate_text = f"{rate:.1f} tok/s" if rate is not None else "n/a"
                        print(
                            f"vllm-mlx {prompt['id']}: "
                            f"TTFT {statistics.median(r['ttft_ms'] for r in trials):.1f} ms, "
                            f"decode {rate_text}"
                        )
                process_profile = monitor.summary()
            status: dict[str, Any] | None = None
            try:
                status = read_json(f"{BASE_URL}/v1/status")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                status = None
            metadata = {
                "startup_seconds_excluded": startup_seconds,
                "process_resources_during_measured_phase": process_profile,
                "server_status": status,
                "server_config": {
                    "model": MODEL_ID,
                    "revision": MODEL_REVISION,
                    "host": "127.0.0.1",
                    "max_num_seqs": 1,
                    "prefix_cache": False,
                    "stream_interval": 1,
                    "temperature": 0,
                    "top_p": 0.9,
                    "top_k": 50,
                    "repetition_penalty": 1.1,
                },
            }
            return results, metadata
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)


def summarize(
    prompts: list[dict[str, str]],
    axiom_profiles: dict[str, dict[str, Any]],
    vllm_trials: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    rows = []
    for prompt in prompts:
        prompt_id = prompt["id"]
        axiom = axiom_profiles[prompt_id]
        axiom_runs = axiom["multi_run"]
        vllm = vllm_trials[prompt_id]
        vllm_rates = [trial["decode_tok_s"] for trial in vllm]
        row = {
            "id": prompt_id,
            "label": prompt["label"],
            "prompt": prompt["content"],
            "axiom": {
                "prompt_tokens": axiom["prompt_tokens"],
                "generated_tokens": axiom["generated_tokens"],
                "ttft_ms_median": axiom_runs["ttft_ms_median"],
                "decode_itl_ms": 1000 / axiom_runs["decode_tok_s_median"],
                "decode_tok_s_median": axiom_runs["decode_tok_s_median"],
                "overall_tok_s": (
                    axiom["generated_tokens"] * 1000 / axiom_runs["total_ms_median"]
                ),
                "end_to_end_ms_median": axiom_runs["total_ms_median"],
                "itl_stats_representative_run": axiom.get("itl_stats"),
                "profile_file": f"axiom-10-prompts/{prompt_id}.json",
            },
            "vllm_mlx": {
                "prompt_tokens_median": statistics.median(
                    trial["prompt_tokens"] for trial in vllm
                ),
                "completion_tokens_median": statistics.median(
                    trial["completion_tokens"] for trial in vllm
                ),
                "ttft_ms_median": statistics.median(
                    trial["ttft_ms"] for trial in vllm
                ),
                "decode_itl_ms_median": median_or_none(
                    [trial["tpot_mean_ms"] for trial in vllm]
                ),
                "decode_tok_s_median": median_or_none(vllm_rates),
                "overall_tok_s_median": statistics.median(
                    trial["overall_tok_s"] for trial in vllm
                ),
                "end_to_end_ms_median": statistics.median(
                    trial["end_to_end_ms"] for trial in vllm
                ),
                "token_event_count_matches_usage": all(
                    trial["token_events_match_completion_tokens"] for trial in vllm
                ),
            },
            "vllm_mlx_trials": vllm,
        }
        rows.append(row)
    return rows


def chart_svg(
    output: Path,
    title: str,
    metric_key: str,
    axis_label: str,
    rows: list[dict[str, Any]],
    max_value: float | None = None,
) -> None:
    width = 1280
    top = 104
    row_height = 48
    left = 246
    plot_width = 760
    height = top + row_height * len(rows) + 52
    values = [
        value
        for row in rows
        for value in (
            row["axiom"].get(metric_key),
            row["vllm_mlx"].get(metric_key),
        )
        if value is not None
    ]
    if not values:
        raise ValueError(f"No data to plot for {metric_key}")
    maximum = max_value or max(values) * 1.12
    colors = {"Axiom": "#1677b8", "vllm-mlx": "#e47724"}
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#202124}.muted{fill:#62676d;font-size:13px}.label{font-size:14px}.title{font-size:23px;font-weight:bold}.axis{stroke:#d9dde1;stroke-width:1}</style>',
        f'<text x="34" y="38" class="title">{html.escape(title)}</text>',
        f'<text x="34" y="64" class="muted">{html.escape(axis_label)}; median of 3 measured trials per prompt, concurrency 1</text>',
    ]
    legend_y = 84
    for index, (name, color) in enumerate(colors.items()):
        x = width - 260 + index * 120
        elements.append(f'<rect x="{x}" y="{legend_y - 10}" width="12" height="12" fill="{color}"/>')
        elements.append(f'<text x="{x + 18}" y="{legend_y}" class="muted">{name}</text>')

    for tick in range(6):
        value = maximum * tick / 5
        x = left + plot_width * tick / 5
        elements.append(f'<line x1="{x:.1f}" y1="{top - 12}" x2="{x:.1f}" y2="{height - 38}" class="axis"/>')
        elements.append(f'<text x="{x:.1f}" y="{height - 16}" text-anchor="middle" class="muted">{value:.0f}</text>')

    for index, row in enumerate(rows):
        center = top + index * row_height + 12
        elements.append(f'<text x="{left - 14}" y="{center + 5}" text-anchor="end" class="label">{html.escape(row["label"])}</text>')
        for engine_index, engine in enumerate(("axiom", "vllm_mlx")):
            value = row[engine].get(metric_key)
            y = center + engine_index * 17 - 8
            color = colors["Axiom" if engine == "axiom" else "vllm-mlx"]
            if value is None:
                elements.append(f'<text x="{left + 5}" y="{y + 12}" class="muted">unavailable</text>')
                continue
            bar_width = max(1.0, plot_width * value / maximum)
            elements.append(f'<rect x="{left}" y="{y}" width="{bar_width:.1f}" height="12" rx="2" fill="{color}"/>')
            elements.append(f'<text x="{left + bar_width + 7:.1f}" y="{y + 11}" class="muted">{value:.1f}</text>')
    elements.append("</svg>")
    output.write_text("\n".join(elements) + "\n")


def prompt_length_chart(output: Path, rows: list[dict[str, Any]]) -> None:
    width, height = 1180, 620
    left, top, plot_width, plot_height = 100, 100, 990, 420
    data = []
    for index, row in enumerate(rows):
        data.append(
            {
                "index": index + 1,
                "label": row["label"],
                "a_tokens": row["axiom"]["prompt_tokens"],
                "a_ttft": row["axiom"]["ttft_ms_median"],
                "v_tokens": row["vllm_mlx"]["prompt_tokens_median"],
                "v_ttft": row["vllm_mlx"]["ttft_ms_median"],
            }
        )
    max_x = max(max(row["a_tokens"], row["v_tokens"]) for row in data) * 1.1
    max_y = max(max(row["a_ttft"], row["v_ttft"]) for row in data) * 1.15
    x_at = lambda value: left + plot_width * value / max_x
    y_at = lambda value: top + plot_height - plot_height * value / max_y
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#202124}.muted{fill:#62676d;font-size:13px}.title{font-size:23px;font-weight:bold}.axis{stroke:#d9dde1;stroke-width:1}</style>',
        '<text x="34" y="38" class="title">Prompt length versus time to first token</text>',
        '<text x="34" y="64" class="muted">Prompt token counts and TTFT are runtime-reported; TTFT includes each runtime’s measurement boundary</text>',
    ]
    for tick in range(6):
        xv, yv = max_x * tick / 5, max_y * tick / 5
        x, y = x_at(xv), y_at(yv)
        elements.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_height}" class="axis"/>')
        elements.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" class="axis"/>')
        elements.append(f'<text x="{x:.1f}" y="{top + plot_height + 24}" text-anchor="middle" class="muted">{xv:.0f}</text>')
        elements.append(f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" class="muted">{yv:.0f}</text>')
    series = [
        ("Axiom", "a_tokens", "a_ttft", "#1677b8", "circle"),
        ("vllm-mlx", "v_tokens", "v_ttft", "#e47724", "square"),
    ]
    for name, x_key, y_key, color, shape in series:
        ordered = sorted(data, key=lambda row: row[x_key])
        points = " ".join(f'{x_at(row[x_key]):.1f},{y_at(row[y_key]):.1f}' for row in ordered)
        elements.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        for row in ordered:
            x, y = x_at(row[x_key]), y_at(row[y_key])
            if shape == "circle":
                elements.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"/>')
            else:
                elements.append(f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" fill="{color}"/>')
            elements.append(f'<text x="{x + 7:.1f}" y="{y - 6:.1f}" class="muted">{row["index"]}</text>')
    for index, (name, _, _, color, shape) in enumerate(series):
        x, y = 870 + index * 130, 82
        elements.append(f'<rect x="{x}" y="{y - 10}" width="12" height="12" fill="{color}"/>')
        elements.append(f'<text x="{x + 18}" y="{y}" class="muted">{name}</text>')
    elements.extend(
        [
            f'<text x="{left + plot_width / 2:.1f}" y="{height - 20}" text-anchor="middle" class="muted">Prompt tokens</text>',
            f'<text x="24" y="{top + plot_height / 2:.1f}" transform="rotate(-90 24 {top + plot_height / 2:.1f})" text-anchor="middle" class="muted">TTFT (ms)</text>',
            "</svg>",
        ]
    )
    output.write_text("\n".join(elements) + "\n")


def main() -> None:
    prompts = load_prompts()
    axiom_profiles = run_axiom(prompts)
    vllm_trials, vllm_metadata = run_vllm_mlx(prompts)
    rows = summarize(prompts, axiom_profiles, vllm_trials)
    if any(
        row["axiom"]["prompt_tokens"] != row["vllm_mlx"]["prompt_tokens_median"]
        for row in rows
    ):
        raise ValueError("Axiom and vllm-mlx prompt token counts do not match")

    runtime_versions = json.loads(
        subprocess.check_output(
            [
                str(VENV / "bin" / "python"),
                "-c",
                "import importlib.metadata as m, json, platform; "
                "print(json.dumps({'python': platform.python_version(), "
                "'vllm_mlx': m.version('vllm-mlx'), 'mlx': m.version('mlx'), "
                "'mlx_lm': m.version('mlx-lm')}))",
            ],
            text=True,
        )
    )
    vllm_valid = all(
        trial["token_events_match_completion_tokens"]
        for trials in vllm_trials.values()
        for trial in trials
    )
    if not vllm_valid:
        raise ValueError("vllm-mlx stream events do not match reported output-token counts")
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "chip": "Apple M4, 10-core CPU/GPU",
            "unified_memory_gb": 16,
            "os": platform.platform(),
            "machine": platform.machine(),
        },
        "model": {
            "axiom": {
                "name": "Llama 3.2 1B Instruct",
                "artifact": "Q4_K_M GGUF",
                "source": "bartowski/Llama-3.2-1B-Instruct-GGUF",
                "sha256": "6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83",
            },
            "vllm_mlx": {
                "name": MODEL_ID,
                "artifact": "MLX 4-bit, group size 64",
                "revision": MODEL_REVISION,
                "model_safetensors_sha256": "35e396644bca888eec399f9c0f843ec7fa78b8f8c5e06841661be62b4edf96dd",
            },
        },
        "runtime": {
            "axiom": "Rust Metal backend; profiler includes token-to-text decoding in step timing",
            "axiom_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "vllm_mlx": {
                **runtime_versions,
                "service": "OpenAI-compatible streaming text-completion API over loopback HTTP",
            },
        },
        "conditions": {
            "prompts": len(prompts),
            "measured_trials_per_prompt": TRIALS,
            "warmup_per_prompt": WARMUP,
            "max_new_tokens": MAX_TOKENS,
            "temperature": 0,
            "sampling": "top_p=0.9, top_k=50, repetition_penalty=1.1",
            "concurrency": 1,
            "vllm_mlx_prefix_cache": "disabled",
            "vllm_mlx_stream_interval": 1,
            "prompt_serialization": "Identical explicit Llama 3.2 Instruct text template on both runtimes",
            "prompt_token_counts_match": True,
            "model_load_time": "excluded",
            "vllm_mlx_token_chunk_count_matches_usage": vllm_valid,
            "limitations": [
                "The two 4-bit artifacts use different quantization formats and are not bitwise-equivalent weights.",
                "Axiom TTFT is a local first engine-step measurement; vllm-mlx TTFT starts before the local HTTP request and ends at the first content chunk.",
                "The vllm-mlx request boundary includes loopback HTTP, SSE framing, and client parsing; this is a serving-path comparison, not kernel-only timing.",
                "Axiom applies no-repeat-ngram-size=3; the vllm-mlx server has no matching setting in this release.",
                "Decode tok/s is recomputed as (generated tokens minus first token) divided by elapsed decode-token intervals; vllm-mlx token timestamps come from one streaming completion event per generated token.",
                "No MSL-kernel TFLOP/s is reported because no paired Metal-kernel timing and operation-count instrumentation is available.",
            ],
        },
        "profiling": vllm_metadata,
        "prompts": rows,
        "axiom_profiles": axiom_profiles,
    }
    RESULT_FILE.write_text(json.dumps(payload, indent=2) + "\n")

    chart_svg(
        PRESENTATION / "ten-prompt-decode-throughput.svg",
        "Decode throughput by prompt",
        "decode_tok_s_median",
        "Generated tokens per second (decode only; higher is better)",
        rows,
    )
    chart_svg(
        PRESENTATION / "ten-prompt-ttft.svg",
        "Time to first token by prompt",
        "ttft_ms_median",
        "Milliseconds (lower is better)",
        rows,
    )
    chart_svg(
        PRESENTATION / "ten-prompt-inter-token-latency.svg",
        "Mean decode inter-token latency by prompt",
        "decode_itl_ms",
        "Milliseconds per decode token (lower is better)",
        rows,
    )
    prompt_length_chart(PRESENTATION / "ten-prompt-length-vs-ttft.svg", rows)
    print(f"Results: {RESULT_FILE}")
    print("Charts: ten-prompt-decode-throughput.svg, ten-prompt-ttft.svg,")
    print("        ten-prompt-inter-token-latency.svg, ten-prompt-length-vs-ttft.svg")


if __name__ == "__main__":
    main()
