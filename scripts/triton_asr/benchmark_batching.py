from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.triton_asr.batching_policy import (
    LATENCY_FIRST_QUEUE_DELAY_US,
    THROUGHPUT_FIRST_QUEUE_DELAY_US,
    DurationBucket,
    build_duration_bucket_plan,
    parse_duration_buckets,
    queue_delay_for_policy,
    repeat_to_size,
    shape_compatible as policy_shape_compatible,
)


CLIENT = ROOT / "scripts/triton_asr/client_beam_triton.py"
DEFAULT_OUTPUT = ROOT / "docs/triton_asr_benchmark_results.md"
@dataclass(frozen=True)
class Workload:
    files: list[Path]
    policy: str
    queue_delay_us: int
    duration_bucket: str
    shape_compatible: bool
    batching_observation: str
    pad_to_samples: int | str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark real offline Triton ASR concurrency or dynamic batching.")
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--url", default="localhost:8001")
    parser.add_argument("--model-name", default="transducer")
    parser.add_argument("--batch-sizes", default="1,2,4,8")
    parser.add_argument(
        "--mode",
        choices=["concurrent", "dynamic"],
        default="concurrent",
        help="concurrent sends normal independent requests; dynamic sends batched-shape requests to a dynamic-batching model.",
    )
    parser.add_argument(
        "--policy",
        choices=["latency_first", "throughput_first", "all_buckets", "both", "all"],
        default="latency_first",
        help="Queueing policy to simulate for mixed-duration workloads.",
    )
    parser.add_argument(
        "--duration-buckets",
        default="0-5,5-15,15-60",
        help="Comma-separated duration buckets in seconds, e.g. 0-5,5-15,15-60.",
    )
    parser.add_argument(
        "--mixed-short-long",
        action="store_true",
        help="Build workload from mixed durations so short-file and long-file latency are reported separately.",
    )
    parser.add_argument(
        "--pad-dynamic-inputs",
        action="store_true",
        help="Right-pad selected dynamic requests to one tensor shape and send AUDIO_LENGTH for true mixed-duration batching.",
    )
    parser.add_argument("--short-p95-sla-ms", type=float, default=None, help="Optional short-file P95 SLA for recommendation fields.")
    parser.add_argument("--long-latency-sla-ms", type=float, default=None, help="Optional long-file latency SLA for recommendation fields.")
    parser.add_argument("--rtf-target", type=float, default=1.0, help="RTF target used for recommendation fields.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--json-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audio_files = sorted(args.audio_dir.glob("*.wav"))
    if not audio_files:
        raise SystemExit(f"No WAV files found in {args.audio_dir}")

    batch_sizes = [int(value.strip()) for value in args.batch_sizes.split(",") if value.strip()]
    if any(size <= 0 for size in batch_sizes):
        raise SystemExit("--batch-sizes must contain positive integers.")

    buckets = parse_duration_buckets(args.duration_buckets)
    policies = expand_policies(args.policy)
    provider = detect_ort_provider_config()
    gpu_info = query_gpu_info()
    rows = []
    for policy in policies:
        for batch_size in batch_sizes:
            workload_plan = build_workload_plan(
                audio_files,
                batch_size=batch_size,
                mode=args.mode,
                policy=policy,
                buckets=buckets,
                mixed_short_long=args.mixed_short_long,
                pad_dynamic_inputs=args.pad_dynamic_inputs,
            )
            gpu_before = gpu_memory_mb()
            started = time.perf_counter()
            results = run_workload_plan(workload_plan, args)
            wall_ms = (time.perf_counter() - started) * 1000
            gpu_after = gpu_memory_mb()
            workload = combine_workloads(workload_plan)
            rows.append(summarize_results(batch_size, args.mode, workload, results, wall_ms, gpu_before, gpu_after, provider, gpu_info))
    rows = apply_sla(
        rows,
        short_p95_sla_ms=args.short_p95_sla_ms,
        long_latency_sla_ms=args.long_latency_sla_ms,
        rtf_target=args.rtf_target,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_markdown(args, rows), encoding="utf-8")
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps({"provider": provider, "gpu": gpu_info, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(f"Wrote benchmark results to {args.output}")


def expand_policies(policy: str) -> list[str]:
    if policy == "both":
        return ["latency_first", "throughput_first"]
    if policy == "all":
        return ["latency_first", "throughput_first", "all_buckets"]
    return [policy]


def run_workload_plan(workloads: list[Workload], args: argparse.Namespace) -> list[dict]:
    results: list[dict] = []
    for workload in workloads:
        results.extend(run_batch(workload, args))
    return results


def run_batch(workload: Workload, args: argparse.Namespace) -> list[dict]:
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=len(workload.files)) as executor:
        pad_to_samples = workload.pad_to_samples if isinstance(workload.pad_to_samples, int) else None
        futures = [executor.submit(run_one, audio, args, pad_to_samples) for audio in workload.files]
        for future in as_completed(futures):
            results.append(future.result())
    return results


def run_one(audio: Path, args: argparse.Namespace, pad_to_samples: int | None = None) -> dict:
    command = [
        sys.executable,
        str(CLIENT),
        "--audio",
        str(audio),
        "--url",
        args.url,
        "--model-name",
        args.model_name,
    ]
    if args.mode == "dynamic":
        command.append("--batched-input")
    if pad_to_samples is not None:
        command.extend(["--pad-to-samples", str(pad_to_samples)])
    completed = subprocess.run(command, text=True, capture_output=True)
    if completed.returncode != 0:
        if completed.stdout:
            print(completed.stdout, file=sys.stderr)
        if completed.stderr:
            print(completed.stderr, file=sys.stderr)
        raise SystemExit(f"Client failed for {audio} with exit code {completed.returncode}")
    return json.loads(completed.stdout)


def select_audio_files(audio_files: list[Path], batch_size: int, mode: str) -> list[Path]:
    if mode == "dynamic":
        # Triton dynamic batching can only merge requests with compatible tensor shapes.
        # Repeating one WAV keeps AUDIO shape identical, so the benchmark measures server-side batching.
        return [audio_files[0]] * batch_size
    return [audio_files[index % len(audio_files)] for index in range(batch_size)]


def build_workload_plan(
    audio_files: list[Path],
    batch_size: int,
    mode: str,
    policy: str,
    buckets: list[DurationBucket],
    mixed_short_long: bool,
    duration_lookup: dict[Path, float] | None = None,
    pad_dynamic_inputs: bool = False,
) -> list[Workload]:
    if mixed_short_long:
        durations = {path: duration_lookup[path] if duration_lookup and path in duration_lookup else audio_duration_sec(path) for path in audio_files}
        sample_counts = {path: audio_sample_count(path) for path in audio_files} if mode == "dynamic" and pad_dynamic_inputs else None
        plan = build_duration_bucket_plan(
            audio_files,
            durations_sec=durations,
            buckets=buckets,
            batch_capacity=batch_size,
            policy=policy,
            sample_counts=sample_counts,
            pad_batches=mode == "dynamic" and pad_dynamic_inputs,
        )
        return [
            Workload(
                files=batch.files,
                policy=batch.policy,
                queue_delay_us=batch.queue_delay_us,
                duration_bucket=batch.bucket_label,
                shape_compatible=batch.shape_compatible,
                batching_observation=observation_for_shape(mode, batch.shape_compatible),
                pad_to_samples=batch.pad_to_samples,
            )
            for batch in plan.batches
        ]
    return [
        build_workload(
            audio_files,
            batch_size=batch_size,
            mode=mode,
            policy=policy,
            buckets=buckets,
            mixed_short_long=mixed_short_long,
            duration_lookup=duration_lookup,
            pad_dynamic_inputs=pad_dynamic_inputs,
        )
    ]


def build_workload(
    audio_files: list[Path],
    batch_size: int,
    mode: str,
    policy: str,
    buckets: list[DurationBucket],
    mixed_short_long: bool,
    duration_lookup: dict[Path, float] | None = None,
    pad_dynamic_inputs: bool = False,
) -> Workload:
    if not mixed_short_long:
        selected = select_audio_files(audio_files, batch_size, mode)
        return Workload(
            files=selected,
            policy=policy,
            queue_delay_us=queue_delay_for_policy(policy),
            duration_bucket="same_shape" if mode == "dynamic" else "round_robin",
            shape_compatible=shape_compatible(selected, duration_lookup),
            batching_observation=observation_for_shape(mode, shape_compatible(selected, duration_lookup)),
            pad_to_samples=dynamic_pad_target(selected, mode, pad_dynamic_inputs),
        )
    workloads = build_workload_plan(
        audio_files,
        batch_size=batch_size,
        mode=mode,
        policy=policy,
        buckets=buckets,
        mixed_short_long=True,
        duration_lookup=duration_lookup,
        pad_dynamic_inputs=pad_dynamic_inputs,
    )
    if len(workloads) != 1:
        raise ValueError(f"Policy {policy} produced {len(workloads)} workloads; use build_workload_plan")
    return workloads[0]

def combine_workloads(workloads: list[Workload]) -> Workload:
    if len(workloads) == 1:
        return workloads[0]
    return Workload(
        files=[path for workload in workloads for path in workload.files],
        policy=workloads[0].policy,
        queue_delay_us=max(workload.queue_delay_us for workload in workloads),
        duration_bucket=" + ".join(workload.duration_bucket for workload in workloads),
        shape_compatible=all(workload.shape_compatible for workload in workloads),
        batching_observation="duration buckets processed separately; short and long files both measured without mixing tensor shapes",
        pad_to_samples="per_bucket",
    )


def audio_duration_sec(path: Path) -> float:
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as handle:
            return handle.getnframes() / float(handle.getframerate())
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ValueError(f"Reading {path.suffix} duration requires the soundfile package.") from exc
    info = sf.info(path)
    return float(info.frames / info.samplerate)


def audio_sample_count(path: Path) -> int:
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as handle:
            return int(handle.getnframes())
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ValueError(f"Reading {path.suffix} duration requires the soundfile package.") from exc
    return int(sf.info(path).frames)


def dynamic_pad_target(paths: list[Path], mode: str, pad_dynamic_inputs: bool) -> int | None:
    if mode != "dynamic" or not pad_dynamic_inputs or not paths:
        return None
    return max(audio_sample_count(path) for path in paths)


def shape_compatible(paths: list[Path], duration_lookup: dict[Path, float] | None = None) -> bool:
    if not paths:
        return False
    if len(set(paths)) == 1:
        return True
    durations = [duration_lookup[path] if duration_lookup and path in duration_lookup else audio_duration_sec(path) for path in paths]
    return policy_shape_compatible(paths, dict(zip(paths, durations)))


def observation_for_shape(mode: str, compatible: bool) -> str:
    if mode != "dynamic":
        return "client-side concurrent requests; Triton model is not dynamically batched"
    if compatible:
        return "shape-compatible requests; Triton dynamic batching can merge them"
    return "mixed tensor shapes; Triton will schedule requests but cannot merge them into one dynamic batch without padding/audio length"


def summarize_results(
    batch_size: int,
    mode: str,
    workload: Workload,
    results: list[dict],
    wall_ms: float,
    gpu_before: int | None,
    gpu_after: int | None,
    provider: str,
    gpu_info: dict[str, object],
) -> dict[str, object]:
    latencies = [float(result["latency_ms"]) for result in results]
    durations = [float(result["duration_sec"]) for result in results]
    audio_seconds = sum(durations)
    short_latencies = [latency for latency, duration in zip(latencies, durations) if duration <= 5.0]
    long_latencies = [latency for latency, duration in zip(latencies, durations) if duration >= 15.0]
    return {
        "batch_size": batch_size,
        "mode": mode,
        "policy": workload.policy,
        "queue_delay_us": workload.queue_delay_us,
        "duration_bucket": workload.duration_bucket,
        "shape_compatible": workload.shape_compatible,
        "batching_observation": workload.batching_observation,
        "pad_to_samples": workload.pad_to_samples,
        "audio_files": len(workload.files),
        "audio_seconds": round(audio_seconds, 3),
        "wall_latency_ms": round(wall_ms, 3),
        "avg_latency_ms": round(statistics.mean(latencies), 3) if latencies else None,
        "p50_latency_ms": round(statistics.median(latencies), 3) if latencies else None,
        "p95_latency_ms": round(percentile(latencies, 0.95), 3) if latencies else None,
        "short_file_p95_ms": round(percentile(short_latencies, 0.95), 3) if short_latencies else None,
        "long_file_latency_ms": round(max(long_latencies), 3) if long_latencies else None,
        "rtf": round((wall_ms / 1000) / audio_seconds, 4) if audio_seconds else None,
        "throughput_audio_sec_per_sec": round(audio_seconds / (wall_ms / 1000), 4) if wall_ms else None,
        "provider": provider,
        "gpu_name": gpu_info.get("name"),
        "gpu_memory_total_mb": gpu_info.get("memory_total_mb"),
        "gpu_memory_before_mb": gpu_before,
        "gpu_memory_after_mb": gpu_after,
    }


def apply_sla(
    rows: list[dict],
    short_p95_sla_ms: float | None,
    long_latency_sla_ms: float | None,
    rtf_target: float | None,
) -> list[dict]:
    analyzed = [dict(row) for row in rows]
    for row in analyzed:
        short_p95 = row.get("short_file_p95_ms")
        long_latency = row.get("long_file_latency_ms")
        rtf = row.get("rtf")
        row["meets_short_p95_sla"] = metric_within(short_p95, short_p95_sla_ms)
        row["meets_long_latency_sla"] = metric_within(long_latency, long_latency_sla_ms)
        row["meets_rtf_target"] = metric_within(rtf, rtf_target)
        row["recommended"] = bool(row["meets_short_p95_sla"] and row["meets_long_latency_sla"] and row["meets_rtf_target"])
        row["sla_observation"] = sla_observation(row)
    return analyzed


def metric_within(value: object, threshold: float | None) -> bool:
    if threshold is None:
        return True
    if value is None:
        return True
    return float(value) <= threshold


def sla_observation(row: dict) -> str:
    failures = []
    if not row["meets_short_p95_sla"]:
        failures.append("short P95 exceeds SLA")
    if not row["meets_long_latency_sla"]:
        failures.append("long latency exceeds SLA")
    if not row["meets_rtf_target"]:
        failures.append("RTF exceeds target")
    if failures:
        return "; ".join(failures)
    return "meets SLA/RTF targets; candidate policy"


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[index]


def gpu_memory_mb() -> int | None:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            capture_output=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    values = [int(line.strip()) for line in completed.stdout.splitlines() if line.strip().isdigit()]
    return max(values) if values else None


def query_gpu_info() -> dict[str, object]:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            text=True,
            capture_output=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"name": None, "memory_total_mb": None, "driver_version": None}
    first = next((line for line in completed.stdout.splitlines() if line.strip()), "")
    if not first:
        return {"name": None, "memory_total_mb": None, "driver_version": None}
    parts = [part.strip() for part in first.split(",")]
    return {
        "name": parts[0] if len(parts) > 0 else None,
        "memory_total_mb": int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None,
        "driver_version": parts[2] if len(parts) > 2 else None,
    }


def detect_ort_provider_config() -> str:
    configured = os.environ.get("ORT_PROVIDERS")
    if configured:
        return configured
    decoder_path = ROOT / "scripts" / "triton_asr" / "custom_beam_decode.py"
    try:
        decoder_source = decoder_path.read_text(encoding="utf-8")
    except OSError:
        return "unknown"
    if "resolve_ort_providers" in decoder_source:
        return "CPUExecutionProvider default; ORT_PROVIDERS configurable"
    if 'providers = ["CPUExecutionProvider"]' in decoder_source:
        return "CPUExecutionProvider"
    return "custom/unknown"


def render_markdown(args: argparse.Namespace, rows: list[dict]) -> str:
    lines = [
        "# Triton ASR Benchmark Results",
        "",
        "These numbers are valid only when generated by real Triton inference against real WAV files.",
        "",
        f"- Audio dir: `{args.audio_dir}`",
        f"- Triton URL: `{args.url}`",
        f"- Model name: `{args.model_name}`",
        "- Client: `scripts/triton_asr/client_beam_triton.py`",
        f"- Mode: `{args.mode}`",
        f"- Policy: `{args.policy}`",
        f"- Duration buckets: `{args.duration_buckets}`",
        f"- Mixed short/long workload: `{args.mixed_short_long}`",
        f"- Pad dynamic inputs: `{args.pad_dynamic_inputs}`",
        mode_description(args.mode),
        "",
        "| Request count | Policy | Queue delay us | Bucket | Shape compatible | Pad samples | Audio files | Audio seconds | Wall latency ms | Avg latency ms | P50 latency ms | P95 latency ms | Short P95 ms | Long latency ms | RTF | Throughput audio sec/s | Recommended | SLA observation | Provider | GPU | GPU total MB | GPU before MB | GPU after MB |",
        "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {batch_size} | {policy} | {queue_delay_us} | {duration_bucket} | {shape_compatible} | "
            "{pad_to_samples} | {audio_files} | {audio_seconds} | {wall_latency_ms} | {avg_latency_ms} | {p50_latency_ms} | "
            "{p95_latency_ms} | {short_file_p95_ms} | {long_file_latency_ms} | {rtf} | "
            "{throughput_audio_sec_per_sec} | {recommended} | {sla_observation} | {provider} | {gpu_name} | {gpu_memory_total_mb} | "
            "{gpu_memory_before_mb} | {gpu_memory_after_mb} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Batching Observations",
            "",
            "| Request count | Policy | Observation |",
            "|---:|---|---|",
        ]
    )
    for row in rows:
        lines.append("| {batch_size} | {policy} | {batching_observation} |".format(**row))
    lines.extend(
        [
            "",
            "Known limitations:",
            "- This benchmark uses offline gRPC requests, not WebSocket streaming.",
            "- Dynamic batching requires shape-compatible tensors; use --pad-dynamic-inputs with AUDIO_LENGTH for mixed durations.",
            "- Mixed short/long dynamic workloads need padding plus AUDIO_LENGTH to merge into one dynamic batch.",
            "- The pretrained model is English LibriSpeech, not Vietnamese.",
            "- Provider is reported from backend configuration; current custom beam decoder defaults to CPUExecutionProvider unless ORT_PROVIDERS is explicitly wired in.",
            "- Results depend on GPU, Triton image, batch sizes, and WAV durations.",
        ]
    )
    return "\n".join(lines) + "\n"


def mode_description(mode: str) -> str:
    if mode == "dynamic":
        return "- Meaning: server-side Triton dynamic batching with batched request tensors."
    return "- Meaning: client-side concurrent requests; the Triton model itself is not dynamically batched."


if __name__ == "__main__":
    main()
