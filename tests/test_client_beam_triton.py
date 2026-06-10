import wave
from pathlib import Path
from types import SimpleNamespace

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


def test_load_audio_for_triton_reads_non_wav_with_soundfile(tmp_path: Path, monkeypatch):
    import scripts.triton_asr.client_beam_triton as client

    flac_path = tmp_path / "sample.flac"
    flac_path.write_bytes(b"placeholder")

    fake_soundfile = SimpleNamespace(
        read=lambda path, dtype, always_2d: (np.array([0.25, -0.25], dtype=np.float32), 16000)
    )
    monkeypatch.setitem(__import__("sys").modules, "soundfile", fake_soundfile)

    audio, sample_rate = client.load_audio_for_triton(flac_path)

    assert sample_rate == 16000
    assert audio.dtype == np.float32
    np.testing.assert_allclose(audio, np.array([0.25, -0.25], dtype=np.float32))


def test_infer_file_uses_batch_dimension_when_requested(tmp_path: Path, monkeypatch):
    import scripts.triton_asr.client_beam_triton as client

    wav_path = tmp_path / "sample.wav"
    samples = np.array([0, 1000, -1000], dtype=np.int16)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(samples.tobytes())

    seen_shapes = {}

    class FakeInferInput:
        def __init__(self, name, shape, datatype):
            self.name = name
            self.shape = tuple(shape)
            self.datatype = datatype
            seen_shapes[name] = self.shape

        def set_data_from_numpy(self, array):
            seen_shapes[f"{self.name}_data"] = tuple(array.shape)

    class FakeResult:
        def as_numpy(self, name):
            return np.array([[b"HELLO"]], dtype=object)

    class FakeClient:
        def __init__(self, url):
            self.url = url

        def infer(self, model_name, inputs, outputs):
            return FakeResult()

    monkeypatch.setattr(client.grpcclient, "InferInput", FakeInferInput)
    monkeypatch.setattr(client.grpcclient, "InferenceServerClient", FakeClient)

    result = client.infer_file(wav_path, "localhost:8001", "transducer_dynamic", batched_input=True)

    assert result["transcript"] == "HELLO"
    assert result["batched_input"] is True
    assert seen_shapes["AUDIO"] == (1, 3)
    assert seen_shapes["AUDIO_data"] == (1, 3)
    assert seen_shapes["SAMPLE_RATE"] == (1, 1)
    assert seen_shapes["AUDIO_LENGTH"] == (1, 1)
    assert seen_shapes["AUDIO_LENGTH_data"] == (1, 1)


def test_infer_file_can_pad_batched_input_for_dynamic_shape_bucketing(tmp_path: Path, monkeypatch):
    import scripts.triton_asr.client_beam_triton as client

    wav_path = tmp_path / "sample.wav"
    samples = np.array([0, 1000, -1000], dtype=np.int16)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(samples.tobytes())

    seen = {}

    class FakeInferInput:
        def __init__(self, name, shape, datatype):
            self.name = name
            seen[name] = tuple(shape)

        def set_data_from_numpy(self, array):
            seen[f"{self.name}_data"] = array.copy()

    class FakeResult:
        def as_numpy(self, name):
            return np.array([[b"PADDED"]], dtype=object)

    class FakeClient:
        def __init__(self, url):
            self.url = url

        def infer(self, model_name, inputs, outputs):
            return FakeResult()

    monkeypatch.setattr(client.grpcclient, "InferInput", FakeInferInput)
    monkeypatch.setattr(client.grpcclient, "InferenceServerClient", FakeClient)

    result = client.infer_file(
        wav_path,
        "localhost:8001",
        "transducer_dynamic",
        batched_input=True,
        pad_to_samples=8,
    )

    assert result["transcript"] == "PADDED"
    assert result["audio_length_samples"] == 3
    assert result["padded_samples"] == 8
    assert seen["AUDIO"] == (1, 8)
    assert seen["AUDIO_LENGTH_data"].tolist() == [[3]]
    np.testing.assert_allclose(seen["AUDIO_data"][0, 3:], np.zeros(5, dtype=np.float32))


def test_infer_file_can_send_on_the_fly_hotwords(tmp_path: Path, monkeypatch):
    import scripts.triton_asr.client_beam_triton as client

    wav_path = tmp_path / "sample.wav"
    samples = np.array([0, 1000, -1000], dtype=np.int16)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(samples.tobytes())

    seen = {}

    class FakeInferInput:
        def __init__(self, name, shape, datatype):
            self.name = name
            self.datatype = datatype
            seen[name] = (tuple(shape), datatype)

        def set_data_from_numpy(self, array):
            seen[f"{self.name}_data"] = array.copy()

    class FakeResult:
        def as_numpy(self, name):
            return np.array([b"HOT"], dtype=object)

    class FakeClient:
        def __init__(self, url):
            self.url = url

        def infer(self, model_name, inputs, outputs):
            seen["input_names"] = [item.name for item in inputs]
            return FakeResult()

    monkeypatch.setattr(client.grpcclient, "InferInput", FakeInferInput)
    monkeypatch.setattr(client.grpcclient, "InferenceServerClient", FakeClient)

    result = client.infer_file(
        wav_path,
        "localhost:8001",
        "transducer_dynamic",
        batched_input=True,
        hotwords=["NVIDIA Triton", "  ", "Icefall"],
    )

    assert result["transcript"] == "HOT"
    assert result["hotwords"] == ["NVIDIA Triton", "Icefall"]
    assert "HOTWORDS" in seen["input_names"]
    assert seen["HOTWORDS"] == ((1, 2), "BYTES")
    assert seen["HOTWORDS_data"].tolist() == [[b"NVIDIA Triton", b"Icefall"]]


def test_infer_file_can_send_domain_and_read_selected_domain(tmp_path: Path, monkeypatch):
    import scripts.triton_asr.client_beam_triton as client

    wav_path = tmp_path / "sample.wav"
    samples = np.array([0, 1000, -1000], dtype=np.int16)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(samples.tobytes())

    seen = {}

    class FakeInferInput:
        def __init__(self, name, shape, datatype):
            self.name = name
            self.datatype = datatype
            seen[name] = (tuple(shape), datatype)

        def set_data_from_numpy(self, array):
            seen[f"{self.name}_data"] = array.copy()

    class FakeOutput:
        def __init__(self, name):
            self.name = name

    class FakeResult:
        def as_numpy(self, name):
            if name == "SELECTED_DOMAIN":
                return np.array([b"civic_tech"], dtype=object)
            return np.array([b"DOMAIN"], dtype=object)

    class FakeClient:
        def __init__(self, url):
            self.url = url

        def infer(self, model_name, inputs, outputs):
            seen["input_names"] = [item.name for item in inputs]
            seen["output_names"] = [item.name for item in outputs]
            return FakeResult()

    monkeypatch.setattr(client.grpcclient, "InferInput", FakeInferInput)
    monkeypatch.setattr(client.grpcclient, "InferRequestedOutput", FakeOutput)
    monkeypatch.setattr(client.grpcclient, "InferenceServerClient", FakeClient)

    result = client.infer_file(
        wav_path,
        "localhost:8001",
        "transducer",
        domain="civic_tech",
    )

    assert result["domain"] == "civic_tech"
    assert result["selected_domain"] == "civic_tech"
    assert "DOMAIN" in seen["input_names"]
    assert "SELECTED_DOMAIN" in seen["output_names"]
    assert seen["DOMAIN"] == ((1,), "BYTES")
    assert seen["DOMAIN_data"].tolist() == [b"civic_tech"]


def test_infer_file_can_send_batched_domain(tmp_path: Path, monkeypatch):
    import scripts.triton_asr.client_beam_triton as client

    wav_path = tmp_path / "sample.wav"
    samples = np.array([0, 1000, -1000], dtype=np.int16)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(samples.tobytes())

    seen = {}

    class FakeInferInput:
        def __init__(self, name, shape, datatype):
            self.name = name
            seen[name] = (tuple(shape), datatype)

        def set_data_from_numpy(self, array):
            seen[f"{self.name}_data"] = array.copy()

    class FakeResult:
        def as_numpy(self, name):
            return np.array([[b"DOMAIN"]], dtype=object)

    class FakeClient:
        def __init__(self, url):
            self.url = url

        def infer(self, model_name, inputs, outputs):
            return FakeResult()

    monkeypatch.setattr(client.grpcclient, "InferInput", FakeInferInput)
    monkeypatch.setattr(client.grpcclient, "InferenceServerClient", FakeClient)

    client.infer_file(
        wav_path,
        "localhost:8001",
        "transducer_dynamic",
        batched_input=True,
        domain="civic_tech",
    )

    assert seen["DOMAIN"] == ((1, 1), "BYTES")
    assert seen["DOMAIN_data"].tolist() == [[b"civic_tech"]]


def test_load_hotword_args_reads_inline_and_file_values(tmp_path: Path):
    from scripts.triton_asr.client_beam_triton import load_hotword_args

    hotwords_file = tmp_path / "hotwords.txt"
    hotwords_file.write_text("Icefall\n# comment\nZipformer\n", encoding="utf-8")

    assert load_hotword_args(["NVIDIA Triton"], hotwords_file) == [
        "NVIDIA Triton",
        "Icefall",
        "Zipformer",
    ]
