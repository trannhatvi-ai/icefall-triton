# So sánh chất lượng model

## Câu hỏi cần trả lời

Mentor hỏi: chất lượng ASR khi serve qua Triton có giống benchmark gốc của model không?

## Model đang đánh giá

- Model: `csukuangfj/icefall-asr-librispeech-pruned-transducer-stateless7-2022-11-11`
- Kiến trúc: Icefall Zipformer transducer, `pruned_transducer_stateless7`
- Runtime hiện tại: ONNX `encoder/decoder/joiner` + custom Python beam search trong Triton Python backend
- Decode hiện tại: custom modified beam-style transducer decode với `BEAM_SIZE=4`

## Baseline gốc từ Icefall

Nguồn: `icefall/egs/librispeech/ASR/RESULTS.md`, mục `pruned_transducer_stateless7 (zipformer)`.

| Cách decode | LibriSpeech test-clean WER | LibriSpeech test-other WER | Ghi chú |
| --- | ---: | ---: | --- |
| greedy search | 2.17 | 5.23 | `--epoch 30 --avg 9 --max-duration 600` |
| modified beam search | 2.15 | 5.20 | `--epoch 30 --avg 9 --max-duration 600` |
| fast beam search | 2.15 | 5.22 | `--epoch 30 --avg 9 --max-duration 600` |
| modified beam search + TransformerLM + LODR | 1.91 | 4.51 | Có thêm LM/LODR, không so trực tiếp với runtime hiện tại |

## Benchmark Triton hiện tại

### Benchmark đúng domain: LibriSpeech

Nguồn:

- `docs/archive/results/librispeech_test_clean_triton_wer_results.md`
- `docs/archive/results/librispeech_test_other_triton_wer_results.md`

Giải thích split:

- `test-clean`: tập test sạch hơn, audio rõ hơn, điều kiện thu âm dễ hơn. Split này dùng để đo chất lượng trong điều kiện tương đối thuận lợi.
- `test-other`: tập test khó hơn, audio/giọng đọc/điều kiện thu âm phức tạp hơn. Split này dùng để kiểm tra độ bền của model trong điều kiện khó hơn.

Vì benchmark gốc của Icefall công bố WER trên cả `test-clean` và `test-other`, phần Triton cũng chạy đúng 2 split này để so sánh công bằng.

Giải thích cột WER:

- `Published WER`: WER gốc do Icefall công bố trong `RESULTS.md` cho model pretrained. Đây là mốc tham chiếu để biết model gốc đạt chất lượng bao nhiêu khi chạy theo pipeline benchmark của Icefall.
- `Triton WER`: WER mình đo lại khi serve cùng model qua Triton, dùng ONNX `encoder/decoder/joiner` và custom beam search trong Triton Python backend. Đây là kết quả thực tế của pipeline serving hiện tại.
- `Chênh lệch`: hiệu giữa `Triton WER` và `Published WER`. Giá trị càng gần 0 thì serving pipeline càng khớp với benchmark gốc.

| Split | Số file | Audio sec | Published WER | Triton WER | Chênh lệch | CER | SER | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test-clean | 2620 | 19452.48 | 0.0215 | 0.021702 | +0.000202 | 0.007311 | 0.275573 | 0.0548 |
| test-other | 2939 | 19229.57 | 0.0520 | 0.052156 | +0.000156 | 0.02312 | 0.456278 | 0.055 |

Kết luận: chất lượng của đường serve Triton ONNX/custom beam search khớp rất sát với baseline `modified beam search` công bố của Icefall trên LibriSpeech.

### Benchmark khác domain: People's Speech

Nguồn: `docs/archive/results/peoples_speech_triton_wer_results.md`.

| Dataset | Số file | Audio sec | WER | CER | SER | Word accuracy | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| People's Speech `clean/validation` subset | 50 | 274.932 | 0.357625 | 0.217822 | 1.0 | 0.708502 | 0.0376 |

## Diễn giải benchmark khác domain

WER `35.76%` trên People's Speech là benchmark thật, nhưng không được so trực tiếp với WER `2.15%` trên LibriSpeech test-clean.

Lý do:

- Baseline gốc được đo trên LibriSpeech `test-clean` và `test-other`.
- People’s Speech khác domain: cách nói, chất lượng thu âm, segmentation và quy ước transcript đều khác.
- Runtime hiện tại không dùng external LM/LODR.
- Custom decode hiện tại là Python/ONNX runtime, không phải đúng code path `decode.py` gốc của Icefall.

## Bước tiếp theo về chất lượng

So sánh nghiêm túc với model gốc đã hoàn tất trên full LibriSpeech `test-clean` và `test-other`. Các bước chất lượng tiếp theo nên là:

| Bước tiếp theo | Lý do |
| --- | --- |
| Chạy lại trên GPU runtime | Container hiện chưa thấy NVIDIA driver, nên latency đang là CPU path |
| Thử model ASR tiếng Việt | Model hiện tại là English LibriSpeech |
| Giữ benchmark People’s Speech | Dùng để kiểm tra độ bền ngoài domain |
