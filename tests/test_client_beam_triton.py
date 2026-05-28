import wave
from pathlib import Path

import numpy as np


def test_load_wav_for_triton_returns_float32_audio_and_sample_rate(tmp_path: Path):
    from scripts.triton_asr.client_beam_triton import load_wav_for_triton

    wav_path = tmp_path / "sample.wav"
    samples = np.array([0, 16384, -16384], dtype=np.int16)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(samples.tobytes())

    audio, sample_rate = load_wav_for_triton(wav_path)

    assert sample_rate == 16000
    assert audio.dtype == np.float32
    assert audio.shape == (3,)
    np.testing.assert_allclose(audio, np.array([0.0, 0.5, -0.5], dtype=np.float32))
