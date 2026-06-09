# Mentor ASR Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the current Triton ASR PoC into a mentor-ready evaluation package covering quality benchmark comparability, batching behavior, long-audio handling, and a Notion-style report.

**Architecture:** Keep Triton as the real serving backend and add focused benchmark/report scripts around it. Separate model-quality evaluation from serving-performance evaluation so WER/CER/SER are not confused with latency/throughput.

**Tech Stack:** Triton Python backend, Icefall ONNX transducer, Python benchmark scripts, People’s Speech/LibriSpeech manifests, Markdown report suitable for Notion paste.

---

### Task 1: Compare Quality Benchmark Against Published Model Baseline

**Files:**
- Modify: `README.md`
- Create: `docs/model_quality_comparison.md`
- Modify: `scripts/triton_asr/benchmark_wer.py`

- [ ] Confirm the published benchmark target for the Icefall LibriSpeech pretrained model.
- [ ] Add a small LibriSpeech eval manifest path so quality can be compared on the same dataset family as the original model benchmark.
- [ ] Run the existing People's Speech benchmark as out-of-domain quality evidence.
- [ ] Document clearly that People’s Speech WER is not directly comparable to LibriSpeech model-card WER because the dataset/domain differs.

### Task 2: Complete Batching Evaluation

**Files:**
- Modify: `scripts/triton_asr/benchmark_batching.py`
- Modify: `docs/triton_asr_benchmark_results.md`
- Modify: `README.md`

- [ ] Separate current client-side concurrency benchmark from real Triton dynamic batching.
- [ ] Inspect `models/triton_beam_asr_model_repository/transducer/config.pbtxt` for batching settings.
- [ ] If the backend supports it safely, add a dynamic batching config experiment.
- [ ] Benchmark batch/concurrency `1/2/4/8/16` with latency, P50/P95, RTF, throughput, and CPU/GPU note.

### Task 3: Handle Long Audio Cleanly

**Files:**
- Modify: `scripts/triton_asr/local_demo_server.py`
- Modify: `scripts/triton_asr/client_beam_triton.py`
- Create or modify: `scripts/triton_asr/client_offline_chunked.py`
- Modify: `README.md`

- [ ] Add one reusable chunked inference path for long WAV files.
- [ ] Split long audio into fixed windows, run Triton per chunk, and concatenate transcript in order.
- [ ] Report per-chunk latency, total latency, total RTF, and transcript.
- [ ] State limitation: this is offline chunking, not realtime streaming.

### Task 4: Mentor-Facing UI Polish

**Files:**
- Modify: `scripts/triton_asr/local_demo_server.py`
- Modify: `README.md`

- [ ] Keep browser audio playback for uploaded WAV.
- [ ] Keep transcript, reference transcript, WER/CER/SER, latency, RTF, and speedup visible.
- [ ] Keep word-level diff: wrong/extra words underlined red, missing reference words boxed red.
- [ ] Ensure result layout does not shift after inference.

### Task 5: Notion-Style Report

**Files:**
- Create: `docs/notion_asr_triton_report.md`
- Modify: `README.md`

- [ ] Write sections: Objective, What was built, How benchmark was run, Quality metrics, Serving metrics, UI demo, Limitations, Mentor feedback pending, Next steps.
- [ ] Include exact artifact paths and commands.
- [ ] Include current blockers: model is English LibriSpeech, no streaming yet, deployment not packaged, GPU not visible inside container.
- [ ] Add report link/path near the top of `README.md`.

