# Documentation Index

This docs folder is intentionally small. The current project scope is customizing
Sherpa's `triton/model_repo_offline`, not maintaining the older custom Python
beam backend or production GPU package.

## Read Order

| Order | File | Purpose |
| ---: | --- | --- |
| 1 | `../README.md` | Current scope, commands, and repository layout |
| 2 | `model_quality_comparison.md` | Historical model-quality context and baseline numbers |

## Generated Artifacts

Do not commit generated runtime assets:

```text
.cache/sherpa/
models/
benchmark/outputs/
*.onnx
*.pt
*.wav
```

The durable source files for this scope live under `scripts/triton_asr/`.
