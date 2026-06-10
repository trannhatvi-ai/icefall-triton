from pathlib import Path


def test_hotword_bias_tokenizes_and_scores_prefixes():
    from scripts.triton_asr.custom_beam_decode import build_hotword_bias, load_tokens, tokenize_hotword

    root = Path(__file__).resolve().parents[1]
    token_to_id = {token: token_id for token_id, token in load_tokens(root / "models/hf_direct_test/onnx/tokens.txt").items()}

    token_ids = tokenize_hotword("yellow lamps", token_to_id)
    bias = build_hotword_bias(["yellow lamps"], token_to_id, score=2.0, complete_score=4.0)

    assert token_ids
    assert bias.score_tokens(token_ids[:1]) > 0.0
    assert bias.score_tokens(token_ids) > bias.score_tokens(token_ids[:1])


def test_ngram_lm_scores_domain_token_context():
    from scripts.triton_asr.custom_beam_decode import build_token_ngram_lm, load_tokens, tokenize_hotword

    root = Path(__file__).resolve().parents[1]
    token_to_id = {token: token_id for token_id, token in load_tokens(root / "models/hf_direct_test/onnx/tokens.txt").items()}
    lm = build_token_ngram_lm(
        ["digital inclusion website", "community internet access"],
        token_to_id,
        order=3,
        weight=0.8,
    )
    domain_tokens = tokenize_hotword("digital inclusion", token_to_id)
    unrelated_tokens = tokenize_hotword("yellow lamps", token_to_id)

    assert lm.score_tokens(domain_tokens) > 0.0
    assert lm.score_tokens(domain_tokens) > lm.score_tokens(unrelated_tokens)


def test_word_ngram_lm_scores_domain_phrase_above_unrelated_text():
    from scripts.triton_asr.custom_beam_decode import build_word_ngram_lm

    lm = build_word_ngram_lm(
        ["digital inclusion website", "community internet access"],
        order=3,
        weight=0.5,
    )

    assert lm.score_text("digital inclusion website") > 0.0
    assert lm.score_text("digital inclusion website") > lm.score_text("yellow lamps")


def test_word_ngram_rescoring_can_select_lower_beam_score_domain_candidate():
    from scripts.triton_asr.custom_beam_decode import (
        CustomBeamTransducer,
        Hypothesis,
        build_word_ngram_lm,
    )

    recognizer = object.__new__(CustomBeamTransducer)
    recognizer.id_to_token = {
        1: "▁YELLOW",
        2: "▁LAMPS",
        3: "▁DIGITAL",
        4: "▁INCLUSION",
    }
    lm = build_word_ngram_lm(["digital inclusion"], order=2, weight=1.0)

    best = recognizer._select_best_hypothesis(
        [
            Hypothesis(tokens=(-1, 0, 1, 2), log_prob=10.0),
            Hypothesis(tokens=(-1, 0, 3, 4), log_prob=9.0),
        ],
        word_ngram_lm=lm,
    )

    assert best.tokens == (-1, 0, 3, 4)


def test_domain_config_loads_default_and_specific_domain(tmp_path: Path):
    from scripts.triton_asr.custom_beam_decode import (
        load_domain_resources,
        save_token_ngram_lm,
        save_word_ngram_lm,
        TokenNgramLanguageModel,
        WordNgramLanguageModel,
    )

    domain_dir = tmp_path / "domains" / "civic_tech"
    domain_dir.mkdir(parents=True)
    (domain_dir / "hotwords.txt").write_text("digital inclusion\n", encoding="utf-8")
    save_token_ngram_lm(TokenNgramLanguageModel({(1, 2): 1.0}, order=2, weight=0.4), domain_dir / "token_ngram.json")
    save_word_ngram_lm(WordNgramLanguageModel({("DIGITAL", "INCLUSION"): 2.0}, order=2, weight=0.5), domain_dir / "word_ngram.json")
    config_path = tmp_path / "domain_config.json"
    config_path.write_text(
        """
{
  "default": {},
  "civic_tech": {
    "hotwords_file": "domains/civic_tech/hotwords.txt",
    "token_ngram_lm_file": "domains/civic_tech/token_ngram.json",
    "token_ngram_lm_weight": 0.1,
    "word_ngram_lm_file": "domains/civic_tech/word_ngram.json",
    "word_ngram_lm_weight": 0.2
  }
}
""".strip(),
        encoding="utf-8",
    )

    domains = load_domain_resources(config_path, base_dir=tmp_path)

    assert set(domains) == {"default", "civic_tech"}
    assert domains["default"].hotwords == ()
    assert domains["civic_tech"].hotwords == ("digital inclusion",)
    assert domains["civic_tech"].token_ngram_lm.weight == 0.1
    assert domains["civic_tech"].word_ngram_lm.weight == 0.2


def test_custom_beam_decode_matches_librispeech_sample():
    from scripts.triton_asr.custom_beam_decode import decode_wav

    root = Path(__file__).resolve().parents[1]
    onnx_dir = root / "models" / "hf_direct_test" / "onnx"
    wav_path = root / "models" / "hf_direct_test" / "test_wavs" / "1089-134686-0001.wav"

    text = decode_wav(
        encoder_path=onnx_dir / "encoder.onnx",
        decoder_path=onnx_dir / "decoder.onnx",
        joiner_path=onnx_dir / "joiner.onnx",
        tokens_path=onnx_dir / "tokens.txt",
        wav_path=wav_path,
        beam_size=4,
    )

    assert (
        text
        == "AFTER EARLY NIGHTFALL THE YELLOW LAMPS WOULD LIGHT UP HERE AND THERE "
        "THE SQUALID QUARTER OF THE BROTHELS"
    )
