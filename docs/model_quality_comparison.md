# Model Quality Comparison

This page keeps the useful quality context for the Icefall LibriSpeech model.
The repository now focuses on Sherpa `triton/model_repo_offline`; removed
archive reports and custom backend files should be regenerated if fresh evidence
is needed.

## Model

- Model: `csukuangfj/icefall-asr-librispeech-pruned-transducer-stateless7-2022-11-11`
- Architecture: Icefall Zipformer transducer, `pruned_transducer_stateless7`
- Current target runtime: Sherpa Triton offline pipeline generated from
  `triton/model_repo_offline`

## Published Icefall Baseline

Source: `icefall/egs/librispeech/ASR/RESULTS.md`, section
`pruned_transducer_stateless7 (zipformer)`.

| Decode | LibriSpeech test-clean WER | LibriSpeech test-other WER | Note |
| --- | ---: | ---: | --- |
| greedy search | 2.17 | 5.23 | `--epoch 30 --avg 9 --max-duration 600` |
| modified beam search | 2.15 | 5.20 | `--epoch 30 --avg 9 --max-duration 600` |
| fast beam search | 2.15 | 5.22 | `--epoch 30 --avg 9 --max-duration 600` |
| modified beam search + TransformerLM + LODR | 1.91 | 4.51 | Uses extra LM/LODR, not directly comparable |

## Historical Triton Measurements

Older runs through the previous serving path measured close to the Icefall
baseline:

| Split | Files | Audio sec | Published WER | Triton WER | Difference | CER | SER | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test-clean | 2620 | 19452.48 | 0.0215 | 0.021702 | +0.000202 | 0.007311 | 0.275573 | 0.0548 |
| test-other | 2939 | 19229.57 | 0.0520 | 0.052156 | +0.000156 | 0.02312 | 0.456278 | 0.055 |

These values are retained as context only. Re-run
`scripts/triton_asr/benchmark_wer.py` against a freshly generated Sherpa model
repository before making current quality claims.

## Out-of-Domain Context

People's Speech `clean/validation` subset was historically much harder:

| Dataset | Files | Audio sec | WER | CER | SER | Word accuracy | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| People's Speech `clean/validation` subset | 50 | 274.932 | 0.357625 | 0.217822 | 1.0 | 0.708502 | 0.0376 |

Do not compare this directly to LibriSpeech `test-clean`; domain, recording
quality, segmentation, and transcript conventions differ.
