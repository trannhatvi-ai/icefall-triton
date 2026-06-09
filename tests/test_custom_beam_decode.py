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
