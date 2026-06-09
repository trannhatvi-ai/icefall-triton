from pathlib import Path


def test_build_duration_bucket_plan_keeps_short_and_long_separate():
    from scripts.triton_asr.batching_policy import DurationBucket, build_duration_bucket_plan

    short_a = Path("short_a.wav")
    short_b = Path("short_b.wav")
    long = Path("long.wav")

    plan = build_duration_bucket_plan(
        [short_a, long, short_b],
        durations_sec={short_a: 2.0, short_b: 2.3, long: 30.0},
        buckets=[
            DurationBucket("0-5", 0.0, 5.0),
            DurationBucket("5-15", 5.0, 15.0),
            DurationBucket("15-60", 15.0, 60.0),
        ],
        batch_capacity=8,
        policy="all_buckets",
    )

    assert [batch.bucket_label for batch in plan.batches] == ["0-5", "15-60"]
    assert plan.batches[0].files == [short_a, short_b]
    assert plan.batches[1].files == [long]
    assert plan.recommended_policy == "all_buckets"


def test_build_duration_bucket_plan_latency_first_only_returns_short_bucket():
    from scripts.triton_asr.batching_policy import DurationBucket, build_duration_bucket_plan

    short = Path("short.wav")
    long = Path("long.wav")

    plan = build_duration_bucket_plan(
        [long, short],
        durations_sec={short: 2.0, long: 30.0},
        buckets=[
            DurationBucket("0-5", 0.0, 5.0),
            DurationBucket("15-60", 15.0, 60.0),
        ],
        batch_capacity=4,
        policy="latency_first",
    )

    assert [batch.bucket_label for batch in plan.batches] == ["0-5"]
    assert plan.batches[0].files == [short, short, short, short]
    assert plan.batches[0].pad_to_samples is None


def test_build_duration_bucket_plan_can_return_padding_targets():
    from scripts.triton_asr.batching_policy import DurationBucket, build_duration_bucket_plan

    a = Path("a.wav")
    b = Path("b.wav")

    plan = build_duration_bucket_plan(
        [a, b],
        durations_sec={a: 2.0, b: 2.5},
        sample_counts={a: 32000, b: 40000},
        buckets=[DurationBucket("0-5", 0.0, 5.0)],
        batch_capacity=4,
        policy="all_buckets",
        pad_batches=True,
    )

    assert plan.batches[0].files == [a, b]
    assert plan.batches[0].pad_to_samples == 40000
    assert plan.batches[0].shape_compatible is True
