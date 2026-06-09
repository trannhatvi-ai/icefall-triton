from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


LATENCY_FIRST_QUEUE_DELAY_US = 20000
THROUGHPUT_FIRST_QUEUE_DELAY_US = 100000


@dataclass(frozen=True)
class DurationBucket:
    label: str
    minimum_sec: float
    maximum_sec: float

    def contains(self, duration_sec: float) -> bool:
        return self.minimum_sec <= duration_sec < self.maximum_sec


@dataclass(frozen=True)
class PlannedBatch:
    files: list[Path]
    policy: str
    bucket_label: str
    queue_delay_us: int
    shape_compatible: bool
    pad_to_samples: int | None = None


@dataclass(frozen=True)
class BatchPlan:
    batches: list[PlannedBatch]
    recommended_policy: str


def parse_duration_buckets(value: str) -> list[DurationBucket]:
    buckets = []
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            continue
        bounds = part.split("-", maxsplit=1)
        if len(bounds) != 2:
            raise ValueError(f"Invalid duration bucket: {part}")
        minimum = float(bounds[0])
        maximum = float(bounds[1])
        if minimum < 0 or maximum <= minimum:
            raise ValueError(f"Invalid duration bucket range: {part}")
        buckets.append(DurationBucket(label=part, minimum_sec=minimum, maximum_sec=maximum))
    if not buckets:
        raise ValueError("At least one duration bucket is required")
    return buckets


def build_duration_bucket_plan(
    files: list[Path],
    durations_sec: dict[Path, float],
    buckets: list[DurationBucket],
    batch_capacity: int,
    policy: str,
    sample_counts: dict[Path, int] | None = None,
    pad_batches: bool = False,
) -> BatchPlan:
    if batch_capacity <= 0:
        raise ValueError("batch_capacity must be positive")
    if not files:
        raise ValueError("files must not be empty")
    if policy == "latency_first":
        batches = [build_latency_first_batch(files, durations_sec, buckets, batch_capacity, sample_counts, pad_batches)]
    elif policy == "throughput_first":
        batches = [build_throughput_first_batch(files, durations_sec, batch_capacity, sample_counts, pad_batches)]
    elif policy == "all_buckets":
        batches = build_all_bucket_batches(files, durations_sec, buckets, batch_capacity, sample_counts, pad_batches)
    else:
        raise ValueError(f"Unsupported policy: {policy}")
    return BatchPlan(batches=batches, recommended_policy=policy)


def build_latency_first_batch(
    files: list[Path],
    durations_sec: dict[Path, float],
    buckets: list[DurationBucket],
    batch_capacity: int,
    sample_counts: dict[Path, int] | None,
    pad_batches: bool,
) -> PlannedBatch:
    for bucket in buckets:
        candidates = sorted(
            [path for path in files if bucket.contains(durations_sec[path])],
            key=lambda path: (durations_sec[path], str(path)),
        )
        if candidates:
            selected = candidates[:batch_capacity]
            if len(selected) < batch_capacity:
                selected = repeat_to_size(selected, batch_capacity)
            return planned_batch(selected, "latency_first", bucket.label, LATENCY_FIRST_QUEUE_DELAY_US, durations_sec, sample_counts, pad_batches)
    selected = choose_throughput_files(files, durations_sec, batch_capacity)
    return planned_batch(selected, "latency_first", "unbucketed", LATENCY_FIRST_QUEUE_DELAY_US, durations_sec, sample_counts, pad_batches)


def build_throughput_first_batch(
    files: list[Path],
    durations_sec: dict[Path, float],
    batch_capacity: int,
    sample_counts: dict[Path, int] | None,
    pad_batches: bool,
) -> PlannedBatch:
    selected = choose_throughput_files(files, durations_sec, batch_capacity)
    return planned_batch(selected, "throughput_first", "mixed", THROUGHPUT_FIRST_QUEUE_DELAY_US, durations_sec, sample_counts, pad_batches)


def build_all_bucket_batches(
    files: list[Path],
    durations_sec: dict[Path, float],
    buckets: list[DurationBucket],
    batch_capacity: int,
    sample_counts: dict[Path, int] | None,
    pad_batches: bool,
) -> list[PlannedBatch]:
    batches = []
    for bucket in buckets:
        selected = sorted(
            [path for path in files if bucket.contains(durations_sec[path])],
            key=lambda path: (durations_sec[path], str(path)),
        )[:batch_capacity]
        if selected:
            batches.append(planned_batch(selected, "all_buckets", bucket.label, LATENCY_FIRST_QUEUE_DELAY_US, durations_sec, sample_counts, pad_batches))
    if not batches:
        raise ValueError("No audio files matched duration buckets")
    return batches


def planned_batch(
    files: list[Path],
    policy: str,
    bucket_label: str,
    queue_delay_us: int,
    durations_sec: dict[Path, float],
    sample_counts: dict[Path, int] | None,
    pad_batches: bool,
) -> PlannedBatch:
    pad_to_samples = max(sample_counts[path] for path in files) if pad_batches and sample_counts else None
    compatible = True if pad_to_samples is not None else shape_compatible(files, durations_sec)
    return PlannedBatch(
        files=files,
        policy=policy,
        bucket_label=bucket_label,
        queue_delay_us=queue_delay_us,
        shape_compatible=compatible,
        pad_to_samples=pad_to_samples,
    )


def choose_throughput_files(files: list[Path], durations_sec: dict[Path, float], batch_capacity: int) -> list[Path]:
    ordered = sorted(files, key=lambda path: (durations_sec[path], str(path)))
    if batch_capacity <= len(ordered):
        if batch_capacity == 1:
            return [ordered[0]]
        selected = [ordered[0], ordered[-1]]
        for path in ordered[1:-1]:
            if len(selected) >= batch_capacity:
                break
            selected.insert(-1, path)
        return selected[:batch_capacity]
    return repeat_to_size(ordered, batch_capacity)


def repeat_to_size(paths: list[Path], size: int) -> list[Path]:
    if not paths:
        raise ValueError("Cannot build workload from an empty path list")
    return [paths[index % len(paths)] for index in range(size)]


def shape_compatible(paths: list[Path], durations_sec: dict[Path, float]) -> bool:
    if not paths:
        return False
    if len(set(paths)) == 1:
        return True
    durations = [durations_sec[path] for path in paths]
    return len({round(duration, 6) for duration in durations}) == 1


def queue_delay_for_policy(policy: str) -> int:
    if policy == "latency_first":
        return LATENCY_FIRST_QUEUE_DELAY_US
    if policy == "throughput_first":
        return THROUGHPUT_FIRST_QUEUE_DELAY_US
    if policy == "all_buckets":
        return LATENCY_FIRST_QUEUE_DELAY_US
    raise ValueError(f"Unsupported policy: {policy}")
