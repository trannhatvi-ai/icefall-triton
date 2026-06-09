# Documentation Index

This directory keeps the readable project documentation separate from benchmark
snapshots. Start with the current report, then use the runbooks only when you
need implementation or rerun detail.

## Current Docs

| File | Purpose |
| --- | --- |
| `notion_asr_triton_report_v3.md` | Current handoff report and final benchmark story |
| `triton_asr_serving.md` | Triton setup, run commands, API smoke test, local UI handoff |
| `triton_python_beam_backend.md` | Backend architecture and custom beam-search explanation |
| `triton_batching_analysis.md` | Dynamic batching, policy, GPU and scaling analysis |
| `model_quality_comparison.md` | Model quality summary across LibriSpeech and People's Speech |
| `triton_batching_chunking_audit.md` | Which batching/chunking artifacts are ready or pending |

## Archive

| Folder | Contents |
| --- | --- |
| `archive/reports/` | Older daily and Notion-style report versions |
| `archive/results/` | Point-in-time benchmark markdown snapshots |

The archive is kept for evidence, but it should not be treated as the main
reader path. Prefer the current docs above unless you are auditing a specific
past benchmark run.

## Artifact Policy

- Keep human-readable summaries in `docs/`.
- Keep historical markdown snapshots in `docs/archive/`.
- Keep machine-readable JSON, logs, and generated audio under
  `benchmark/outputs/`; that folder is ignored by Git.
- Do not move model weights, ONNX files, audio datasets, or benchmark outputs
  into Git-tracked docs.
