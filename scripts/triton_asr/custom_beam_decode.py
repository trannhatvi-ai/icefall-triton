from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import kaldifeat
import numpy as np
import onnxruntime as ort
import torch


BLANK_ID = 0
SOS_EOS_ID = 1
UNK_ID = 2
CONTEXT_SIZE = 2


@dataclass(frozen=True)
class Hypothesis:
    tokens: tuple[int, ...]
    log_prob: float

    @property
    def key(self) -> tuple[int, ...]:
        return self.tokens


class HypothesisList:
    def __init__(self) -> None:
        self._data: dict[tuple[int, ...], Hypothesis] = {}

    def add(self, hyp: Hypothesis) -> None:
        old = self._data.get(hyp.key)
        if old is None:
            self._data[hyp.key] = hyp
            return
        self._data[hyp.key] = Hypothesis(
            tokens=hyp.tokens,
            log_prob=np.logaddexp(old.log_prob, hyp.log_prob).item(),
        )

    def __iter__(self) -> Iterable[Hypothesis]:
        return iter(self._data.values())

    def best(self) -> Hypothesis:
        if not self._data:
            raise RuntimeError("No active hypotheses")
        return max(
            self._data.values(),
            key=lambda h: h.log_prob / max(1, len([t for t in h.tokens if t > 0])),
        )


class CustomBeamTransducer:
    def __init__(
        self,
        encoder_path: Path | str,
        decoder_path: Path | str,
        joiner_path: Path | str,
        tokens_path: Path | str,
        num_threads: int = 2,
    ) -> None:
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = num_threads
        session_options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]

        self.encoder = ort.InferenceSession(str(encoder_path), session_options, providers=providers)
        self.decoder = ort.InferenceSession(str(decoder_path), session_options, providers=providers)
        self.joiner = ort.InferenceSession(str(joiner_path), session_options, providers=providers)
        self.id_to_token = load_tokens(tokens_path)
        self.fbank = make_fbank()

    def decode_samples(
        self,
        samples: np.ndarray,
        sample_rate: int,
        beam_size: int = 4,
        temperature: float = 1.0,
        blank_penalty: float = 0.0,
    ) -> str:
        if sample_rate != 16000:
            raise ValueError(f"Expected 16 kHz audio, got {sample_rate}")
        if samples.ndim != 1:
            raise ValueError(f"Expected mono 1-D audio, got shape {samples.shape}")

        features = self._compute_features(samples)
        encoder_out, encoder_out_lens = self.encoder.run(
            None,
            {
                "x": features[None, :, :].astype(np.float32),
                "x_lens": np.array([features.shape[0]], dtype=np.int64),
            },
        )
        valid_frames = int(encoder_out_lens[0])
        token_ids = self._modified_beam_search(
            encoder_out[0, :valid_frames],
            beam_size=beam_size,
            temperature=temperature,
            blank_penalty=blank_penalty,
        )
        return token_ids_to_text(token_ids, self.id_to_token)

    def _compute_features(self, samples: np.ndarray) -> np.ndarray:
        samples = np.asarray(samples, dtype=np.float32)
        feats = self.fbank(torch.from_numpy(samples))
        return feats.cpu().numpy().astype(np.float32)

    def _modified_beam_search(
        self,
        encoder_out: np.ndarray,
        beam_size: int,
        temperature: float,
        blank_penalty: float,
    ) -> list[int]:
        active = HypothesisList()
        active.add(Hypothesis(tokens=(-1, BLANK_ID), log_prob=0.0))

        for frame in encoder_out:
            hyps = list(active)
            decoder_input = np.array(
                [h.tokens[-CONTEXT_SIZE:] for h in hyps],
                dtype=np.int64,
            )
            decoder_out = self.decoder.run(None, {"y": decoder_input})[0]
            repeated_encoder = np.repeat(frame[None, :], repeats=len(hyps), axis=0).astype(np.float32)
            logits = self.joiner.run(
                None,
                {
                    "encoder_out": repeated_encoder,
                    "decoder_out": decoder_out.astype(np.float32),
                },
            )[0]
            if blank_penalty:
                logits[:, BLANK_ID] -= blank_penalty

            vocab_size = logits.shape[-1]
            log_probs = log_softmax(logits / temperature, axis=-1)
            base_scores = np.array([h.log_prob for h in hyps], dtype=np.float32)[:, None]
            scores = (log_probs + base_scores).reshape(-1)

            top_count = min(beam_size, scores.shape[0])
            top_indexes = np.argpartition(scores, -top_count)[-top_count:]
            top_indexes = top_indexes[np.argsort(scores[top_indexes])[::-1]]

            next_active = HypothesisList()
            for flat_index in top_indexes:
                hyp_index = int(flat_index // vocab_size)
                token = int(flat_index % vocab_size)
                hyp = hyps[hyp_index]
                new_tokens = hyp.tokens
                if token not in (BLANK_ID, UNK_ID):
                    new_tokens = hyp.tokens + (token,)
                next_active.add(Hypothesis(tokens=new_tokens, log_prob=float(scores[flat_index])))
            active = next_active

        best = active.best()
        return [t for t in best.tokens[CONTEXT_SIZE:] if t not in (BLANK_ID, UNK_ID)]


def make_fbank() -> kaldifeat.Fbank:
    opts = kaldifeat.FbankOptions()
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400.0
    return kaldifeat.Fbank(opts)


def load_tokens(path: Path | str) -> dict[int, str]:
    ans: dict[int, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        token, token_id = line.rsplit(maxsplit=1)
        ans[int(token_id)] = token
    return ans


def token_ids_to_text(token_ids: list[int], id_to_token: dict[int, str]) -> str:
    pieces = [id_to_token[i] for i in token_ids if i in id_to_token]
    text = "".join(pieces)
    text = text.replace("▁", " ").strip()
    return " ".join(text.split())


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    shifted = x - x_max
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def read_wav(path: Path | str) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.getnframes()
        if channels != 1:
            raise ValueError(f"Expected mono WAV, got channels={channels}")
        if sample_width != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got sample_width={sample_width}")
        samples = np.frombuffer(handle.readframes(frames), dtype=np.int16).astype(np.float32)
    return samples / 32768.0, sample_rate


def decode_wav(
    encoder_path: Path | str,
    decoder_path: Path | str,
    joiner_path: Path | str,
    tokens_path: Path | str,
    wav_path: Path | str,
    beam_size: int = 4,
) -> str:
    samples, sample_rate = read_wav(wav_path)
    recognizer = CustomBeamTransducer(
        encoder_path=encoder_path,
        decoder_path=decoder_path,
        joiner_path=joiner_path,
        tokens_path=tokens_path,
    )
    return recognizer.decode_samples(samples, sample_rate, beam_size=beam_size)
