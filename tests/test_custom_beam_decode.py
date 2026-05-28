from pathlib import Path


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
