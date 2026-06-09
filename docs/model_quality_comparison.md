# So sÃ¡nh cháº¥t lÆ°á»£ng model

## CÃ¢u há»i cáº§n tráº£ lá»i

Mentor há»i: cháº¥t lÆ°á»£ng ASR khi serve qua Triton cÃ³ giá»‘ng benchmark gá»‘c cá»§a model khÃ´ng?

## Model Ä‘ang Ä‘Ã¡nh giÃ¡

- Model: `csukuangfj/icefall-asr-librispeech-pruned-transducer-stateless7-2022-11-11`
- Kiáº¿n trÃºc: Icefall Zipformer transducer, `pruned_transducer_stateless7`
- Runtime hiá»‡n táº¡i: ONNX `encoder/decoder/joiner` + custom Python beam search trong Triton Python backend
- Decode hiá»‡n táº¡i: custom modified beam-style transducer decode vá»›i `BEAM_SIZE=4`

## Baseline gá»‘c tá»« Icefall

Nguá»“n: `icefall/egs/librispeech/ASR/RESULTS.md`, má»¥c `pruned_transducer_stateless7 (zipformer)`.

| CÃ¡ch decode | LibriSpeech test-clean WER | LibriSpeech test-other WER | Ghi chÃº |
| --- | ---: | ---: | --- |
| greedy search | 2.17 | 5.23 | `--epoch 30 --avg 9 --max-duration 600` |
| modified beam search | 2.15 | 5.20 | `--epoch 30 --avg 9 --max-duration 600` |
| fast beam search | 2.15 | 5.22 | `--epoch 30 --avg 9 --max-duration 600` |
| modified beam search + TransformerLM + LODR | 1.91 | 4.51 | CÃ³ thÃªm LM/LODR, khÃ´ng so trá»±c tiáº¿p vá»›i runtime hiá»‡n táº¡i |

## Benchmark Triton hiá»‡n táº¡i

### Benchmark Ä‘Ãºng domain: LibriSpeech

Nguá»“n:

- `docs/archive/results/librispeech_test_clean_triton_wer_results.md`
- `docs/archive/results/librispeech_test_other_triton_wer_results.md`

Giáº£i thÃ­ch split:

- `test-clean`: táº­p test sáº¡ch hÆ¡n, audio rÃµ hÆ¡n, Ä‘iá»u kiá»‡n thu Ã¢m dá»… hÆ¡n. Split nÃ y dÃ¹ng Ä‘á»ƒ Ä‘o cháº¥t lÆ°á»£ng trong Ä‘iá»u kiá»‡n tÆ°Æ¡ng Ä‘á»‘i thuáº­n lá»£i.
- `test-other`: táº­p test khÃ³ hÆ¡n, audio/giá»ng Ä‘á»c/Ä‘iá»u kiá»‡n thu Ã¢m phá»©c táº¡p hÆ¡n. Split nÃ y dÃ¹ng Ä‘á»ƒ kiá»ƒm tra Ä‘á»™ bá»n cá»§a model trong Ä‘iá»u kiá»‡n khÃ³ hÆ¡n.

VÃ¬ benchmark gá»‘c cá»§a Icefall cÃ´ng bá»‘ WER trÃªn cáº£ `test-clean` vÃ  `test-other`, pháº§n Triton cÅ©ng cháº¡y Ä‘Ãºng 2 split nÃ y Ä‘á»ƒ so sÃ¡nh cÃ´ng báº±ng.

Giáº£i thÃ­ch cá»™t WER:

- `Published WER`: WER gá»‘c do Icefall cÃ´ng bá»‘ trong `RESULTS.md` cho model pretrained. ÄÃ¢y lÃ  má»‘c tham chiáº¿u Ä‘á»ƒ biáº¿t model gá»‘c Ä‘áº¡t cháº¥t lÆ°á»£ng bao nhiÃªu khi cháº¡y theo pipeline benchmark cá»§a Icefall.
- `Triton WER`: WER mÃ¬nh Ä‘o láº¡i khi serve cÃ¹ng model qua Triton, dÃ¹ng ONNX `encoder/decoder/joiner` vÃ  custom beam search trong Triton Python backend. ÄÃ¢y lÃ  káº¿t quáº£ thá»±c táº¿ cá»§a pipeline serving hiá»‡n táº¡i.
- `ChÃªnh lá»‡ch`: hiá»‡u giá»¯a `Triton WER` vÃ  `Published WER`. GiÃ¡ trá»‹ cÃ ng gáº§n 0 thÃ¬ serving pipeline cÃ ng khá»›p vá»›i benchmark gá»‘c.

| Split | Sá»‘ file | Audio sec | Published WER | Triton WER | ChÃªnh lá»‡ch | CER | SER | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test-clean | 2620 | 19452.48 | 0.0215 | 0.021702 | +0.000202 | 0.007311 | 0.275573 | 0.0548 |
| test-other | 2939 | 19229.57 | 0.0520 | 0.052156 | +0.000156 | 0.02312 | 0.456278 | 0.055 |

Káº¿t luáº­n: cháº¥t lÆ°á»£ng cá»§a Ä‘Æ°á»ng serve Triton ONNX/custom beam search khá»›p ráº¥t sÃ¡t vá»›i baseline `modified beam search` cÃ´ng bá»‘ cá»§a Icefall trÃªn LibriSpeech.

### Benchmark khÃ¡c domain: People's Speech

Nguá»“n: `docs/archive/results/peoples_speech_triton_wer_results.md`.

| Dataset | Sá»‘ file | Audio sec | WER | CER | SER | Word accuracy | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| People's Speech `clean/validation` subset | 50 | 274.932 | 0.357625 | 0.217822 | 1.0 | 0.708502 | 0.0376 |

## Diá»…n giáº£i benchmark khÃ¡c domain

WER `35.76%` trÃªn People's Speech lÃ  benchmark tháº­t, nhÆ°ng khÃ´ng Ä‘Æ°á»£c so trá»±c tiáº¿p vá»›i WER `2.15%` trÃªn LibriSpeech test-clean.

LÃ½ do:

- Baseline gá»‘c Ä‘Æ°á»£c Ä‘o trÃªn LibriSpeech `test-clean` vÃ  `test-other`.
- Peopleâ€™s Speech khÃ¡c domain: cÃ¡ch nÃ³i, cháº¥t lÆ°á»£ng thu Ã¢m, segmentation vÃ  quy Æ°á»›c transcript Ä‘á»u khÃ¡c.
- Runtime hiá»‡n táº¡i khÃ´ng dÃ¹ng external LM/LODR.
- Custom decode hiá»‡n táº¡i lÃ  Python/ONNX runtime, khÃ´ng pháº£i Ä‘Ãºng code path `decode.py` gá»‘c cá»§a Icefall.

## BÆ°á»›c tiáº¿p theo vá» cháº¥t lÆ°á»£ng

So sÃ¡nh nghiÃªm tÃºc vá»›i model gá»‘c Ä‘Ã£ hoÃ n táº¥t trÃªn full LibriSpeech `test-clean` vÃ  `test-other`. CÃ¡c bÆ°á»›c cháº¥t lÆ°á»£ng tiáº¿p theo nÃªn lÃ :

| BÆ°á»›c tiáº¿p theo | LÃ½ do |
| --- | --- |
| Cháº¡y láº¡i trÃªn GPU runtime | Container hiá»‡n chÆ°a tháº¥y NVIDIA driver, nÃªn latency Ä‘ang lÃ  CPU path |
| Thá»­ model ASR tiáº¿ng Viá»‡t | Model hiá»‡n táº¡i lÃ  English LibriSpeech |
| Giá»¯ benchmark Peopleâ€™s Speech | DÃ¹ng Ä‘á»ƒ kiá»ƒm tra Ä‘á»™ bá»n ngoÃ i domain |
