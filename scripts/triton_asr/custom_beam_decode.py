from __future__ import annotations

import json
import math
import os
import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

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


@dataclass(frozen=True)
class HotwordBias:
    token_sequences: tuple[tuple[int, ...], ...]
    score: float = 2.0
    complete_score: float = 4.0

    def score_tokens(self, tokens: Sequence[int]) -> float:
        if not self.token_sequences:
            return 0.0
        best = 0.0
        token_tuple = tuple(tokens)
        for sequence in self.token_sequences:
            match_len = suffix_prefix_match(token_tuple, sequence)
            if match_len == 0:
                continue
            bonus = self.score * match_len
            if match_len == len(sequence):
                bonus += self.complete_score
            best = max(best, bonus)
        return best


@dataclass(frozen=True)
class TokenNgramLanguageModel:
    ngram_scores: dict[tuple[int, ...], float]
    order: int = 3
    weight: float = 0.0

    def score_tokens(self, tokens: Sequence[int]) -> float:
        if not self.ngram_scores or self.weight == 0.0:
            return 0.0
        token_tuple = tuple(tokens)
        max_order = min(self.order, len(token_tuple))
        for length in range(max_order, 0, -1):
            score = self.ngram_scores.get(token_tuple[-length:])
            if score is not None:
                return self.weight * score
        return 0.0


@dataclass(frozen=True)
class WordNgramLanguageModel:
    ngram_scores: dict[tuple[str, ...], float]
    order: int = 3
    weight: float = 0.0

    def score_text(self, text: str) -> float:
        if not self.ngram_scores or self.weight == 0.0:
            return 0.0
        words = normalize_words(text)
        total = 0.0
        for index in range(len(words)):
            max_order = min(self.order, index + 1)
            for length in range(max_order, 0, -1):
                score = self.ngram_scores.get(tuple(words[index + 1 - length : index + 1]))
                if score is not None:
                    total += score
                    break
        return self.weight * total


@dataclass(frozen=True)
class DecodeCandidate:
    transcript: str
    beam_score: float
    word_lm_score: float
    combined_score: float


@dataclass(frozen=True)
class DecodeResult:
    transcript: str
    candidates: tuple[DecodeCandidate, ...]


@dataclass(frozen=True)
class DomainResources:
    hotwords: tuple[str, ...]
    token_ngram_lm: TokenNgramLanguageModel
    word_ngram_lm: WordNgramLanguageModel


class CustomBeamTransducer:
    def __init__(
        self,
        encoder_path: Path | str,
        decoder_path: Path | str,
        joiner_path: Path | str,
        tokens_path: Path | str,
        num_threads: int = 2,
        static_hotwords: Sequence[str] | None = None,
        hotword_score: float = 2.0,
        hotword_complete_score: float = 4.0,
        ngram_lm: TokenNgramLanguageModel | None = None,
        word_ngram_lm: WordNgramLanguageModel | None = None,
    ) -> None:
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = num_threads
        session_options.inter_op_num_threads = 1
        providers = resolve_ort_providers()

        self.encoder = ort.InferenceSession(str(encoder_path), session_options, providers=providers)
        self.decoder = ort.InferenceSession(str(decoder_path), session_options, providers=providers)
        self.joiner = ort.InferenceSession(str(joiner_path), session_options, providers=providers)
        self.id_to_token = load_tokens(tokens_path)
        self.token_to_id = {token: token_id for token_id, token in self.id_to_token.items()}
        self.hotword_score = hotword_score
        self.hotword_complete_score = hotword_complete_score
        self.static_hotword_bias = build_hotword_bias(
            static_hotwords or [],
            self.token_to_id,
            score=hotword_score,
            complete_score=hotword_complete_score,
        )
        self.ngram_lm = ngram_lm or TokenNgramLanguageModel(ngram_scores={}, weight=0.0)
        self.word_ngram_lm = word_ngram_lm or WordNgramLanguageModel(ngram_scores={}, weight=0.0)
        self.fbank = make_fbank()

    def decode_samples(
        self,
        samples: np.ndarray,
        sample_rate: int,
        beam_size: int = 4,
        temperature: float = 1.0,
        blank_penalty: float = 0.0,
        hotwords: Sequence[str] | None = None,
        ngram_lm: TokenNgramLanguageModel | None = None,
        word_ngram_lm: WordNgramLanguageModel | None = None,
        nbest: int = 8,
    ) -> str:
        return self.decode_samples_with_metadata(
            samples=samples,
            sample_rate=sample_rate,
            beam_size=beam_size,
            temperature=temperature,
            blank_penalty=blank_penalty,
            hotwords=hotwords,
            ngram_lm=ngram_lm,
            word_ngram_lm=word_ngram_lm,
            nbest=nbest,
        ).transcript

    def decode_samples_with_metadata(
        self,
        samples: np.ndarray,
        sample_rate: int,
        beam_size: int = 4,
        temperature: float = 1.0,
        blank_penalty: float = 0.0,
        hotwords: Sequence[str] | None = None,
        ngram_lm: TokenNgramLanguageModel | None = None,
        word_ngram_lm: WordNgramLanguageModel | None = None,
        nbest: int = 8,
    ) -> DecodeResult:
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
        hotword_bias = self._build_request_hotword_bias(hotwords)
        active_token_lm = ngram_lm or self.ngram_lm
        active_word_lm = word_ngram_lm or self.word_ngram_lm
        if beam_size <= 1:
            token_ids = self._greedy_search(
                encoder_out[0, :valid_frames],
                blank_penalty=blank_penalty,
            )
            transcript = token_ids_to_text(token_ids, self.id_to_token)
            return DecodeResult(
                transcript=transcript,
                candidates=(
                    DecodeCandidate(
                        transcript=transcript,
                        beam_score=0.0,
                        word_lm_score=active_word_lm.score_text(transcript),
                        combined_score=active_word_lm.score_text(transcript),
                    ),
                ),
            )
        else:
            hypotheses = self._modified_beam_search(
                encoder_out[0, :valid_frames],
                beam_size=beam_size,
                temperature=temperature,
                blank_penalty=blank_penalty,
                hotword_bias=hotword_bias,
                ngram_lm=active_token_lm,
                nbest=nbest,
            )
            best = self._select_best_hypothesis(hypotheses, active_word_lm)
            candidates = tuple(
                self._candidate_from_hypothesis(hypothesis, active_word_lm)
                for hypothesis in hypotheses
            )
            return DecodeResult(
                transcript=token_ids_to_text(self._hypothesis_token_ids(best), self.id_to_token),
                candidates=candidates,
            )

    def _build_request_hotword_bias(self, hotwords: Sequence[str] | None) -> HotwordBias:
        if not hotwords:
            return self.static_hotword_bias
        merged = list(self.static_hotword_bias.token_sequences)
        request_bias = build_hotword_bias(
            hotwords,
            self.token_to_id,
            score=self.hotword_score,
            complete_score=self.hotword_complete_score,
        )
        merged.extend(request_bias.token_sequences)
        return HotwordBias(
            token_sequences=tuple(dict.fromkeys(merged)),
            score=self.hotword_score,
            complete_score=self.hotword_complete_score,
        )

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
        hotword_bias: HotwordBias,
        ngram_lm: TokenNgramLanguageModel,
        nbest: int = 8,
    ) -> list[Hypothesis]:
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
                score = float(scores[flat_index])
                if token not in (BLANK_ID, UNK_ID):
                    score += hotword_bias.score_tokens(new_tokens[CONTEXT_SIZE:])
                    score += ngram_lm.score_tokens(new_tokens[CONTEXT_SIZE:])
                next_active.add(Hypothesis(tokens=new_tokens, log_prob=score))
            active = next_active

        return self._rank_hypotheses(list(active), limit=nbest)

    def _rank_hypotheses(self, hypotheses: Sequence[Hypothesis], limit: int = 8) -> list[Hypothesis]:
        if not hypotheses:
            raise RuntimeError("No active hypotheses")
        return sorted(
            hypotheses,
            key=lambda h: h.log_prob / max(1, len(self._hypothesis_token_ids(h))),
            reverse=True,
        )[: max(1, limit)]

    def _select_best_hypothesis(
        self,
        hypotheses: Sequence[Hypothesis],
        word_ngram_lm: WordNgramLanguageModel,
    ) -> Hypothesis:
        if not hypotheses:
            raise RuntimeError("No active hypotheses")
        return max(
            hypotheses,
            key=lambda h: self._candidate_from_hypothesis(h, word_ngram_lm).combined_score,
        )

    def _candidate_from_hypothesis(
        self,
        hypothesis: Hypothesis,
        word_ngram_lm: WordNgramLanguageModel,
    ) -> DecodeCandidate:
        token_ids = self._hypothesis_token_ids(hypothesis)
        transcript = token_ids_to_text(token_ids, self.id_to_token)
        word_lm_score = word_ngram_lm.score_text(transcript)
        return DecodeCandidate(
            transcript=transcript,
            beam_score=hypothesis.log_prob,
            word_lm_score=word_lm_score,
            combined_score=hypothesis.log_prob + word_lm_score,
        )

    @staticmethod
    def _hypothesis_token_ids(hypothesis: Hypothesis) -> list[int]:
        return [t for t in hypothesis.tokens[CONTEXT_SIZE:] if t not in (BLANK_ID, UNK_ID)]

    def _greedy_search(
        self,
        encoder_out: np.ndarray,
        blank_penalty: float,
    ) -> list[int]:
        hyp = [-1, BLANK_ID]
        for frame in encoder_out:
            decoder_input = np.array([hyp[-CONTEXT_SIZE:]], dtype=np.int64)
            decoder_out = self.decoder.run(None, {"y": decoder_input})[0]
            logits = self.joiner.run(
                None,
                {
                    "encoder_out": frame[None, :].astype(np.float32),
                    "decoder_out": decoder_out.astype(np.float32),
                },
            )[0]
            if blank_penalty:
                logits[:, BLANK_ID] -= blank_penalty
            token = int(np.argmax(logits[0]))
            if token not in (BLANK_ID, UNK_ID):
                hyp.append(token)
        return [t for t in hyp[CONTEXT_SIZE:] if t not in (BLANK_ID, UNK_ID)]


def make_fbank() -> kaldifeat.Fbank:
    opts = kaldifeat.FbankOptions()
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400.0
    return kaldifeat.Fbank(opts)


def resolve_ort_providers() -> list[str]:
    requested = [
        provider.strip()
        for provider in os.environ.get("ORT_PROVIDERS", "CPUExecutionProvider").split(",")
        if provider.strip()
    ]
    available = set(ort.get_available_providers())
    selected = [provider for provider in requested if provider in available]
    if selected:
        return selected
    return ["CPUExecutionProvider"]


def load_tokens(path: Path | str) -> dict[int, str]:
    ans: dict[int, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        token, token_id = line.rsplit(maxsplit=1)
        ans[int(token_id)] = token
    return ans


def load_hotwords(path: Path | str | None) -> list[str]:
    if path is None:
        return []
    hotword_path = Path(path)
    if not hotword_path.is_file():
        return []
    hotwords: list[str] = []
    for line in hotword_path.read_text(encoding="utf-8").splitlines():
        value = line.split("#", 1)[0].strip()
        if value:
            hotwords.append(value)
    return hotwords


def load_token_ngram_lm(path: Path | str | None, weight: float | None = None) -> TokenNgramLanguageModel:
    if path is None:
        return TokenNgramLanguageModel(ngram_scores={}, weight=0.0)
    lm_path = Path(path)
    if not lm_path.is_file():
        return TokenNgramLanguageModel(ngram_scores={}, weight=0.0)
    payload = json.loads(lm_path.read_text(encoding="utf-8"))
    configured_weight = float(payload.get("weight", 0.0))
    return TokenNgramLanguageModel(
        ngram_scores={
            tuple(int(item) for item in key.split()): float(value)
            for key, value in payload.get("ngram_scores", {}).items()
        },
        order=int(payload.get("order", 3)),
        weight=configured_weight if weight is None else weight,
    )


def save_token_ngram_lm(lm: TokenNgramLanguageModel, path: Path | str) -> None:
    payload = {
        "order": lm.order,
        "weight": lm.weight,
        "ngram_scores": {
            " ".join(str(token_id) for token_id in key): value
            for key, value in sorted(lm.ngram_scores.items())
        },
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_word_ngram_lm(path: Path | str | None, weight: float | None = None) -> WordNgramLanguageModel:
    if path is None:
        return WordNgramLanguageModel(ngram_scores={}, weight=0.0)
    lm_path = Path(path)
    if not lm_path.is_file():
        return WordNgramLanguageModel(ngram_scores={}, weight=0.0)
    payload = json.loads(lm_path.read_text(encoding="utf-8"))
    configured_weight = float(payload.get("weight", 0.0))
    return WordNgramLanguageModel(
        ngram_scores={
            tuple(item for item in key.split()): float(value)
            for key, value in payload.get("ngram_scores", {}).items()
        },
        order=int(payload.get("order", 3)),
        weight=configured_weight if weight is None else weight,
    )


def save_word_ngram_lm(lm: WordNgramLanguageModel, path: Path | str) -> None:
    payload = {
        "order": lm.order,
        "weight": lm.weight,
        "ngram_scores": {
            " ".join(key): value
            for key, value in sorted(lm.ngram_scores.items())
        },
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_token_ngram_lm(
    lines: Sequence[str],
    token_to_id: dict[str, int],
    order: int = 3,
    weight: float = 0.8,
) -> TokenNgramLanguageModel:
    counts: dict[tuple[int, ...], int] = {}
    for line in lines:
        token_ids = tokenize_hotword(line, token_to_id)
        for index in range(len(token_ids)):
            for length in range(1, min(order, index + 1) + 1):
                key = tuple(token_ids[index + 1 - length : index + 1])
                counts[key] = counts.get(key, 0) + 1
    scores = {
        key: math.log1p(count) * len(key)
        for key, count in counts.items()
    }
    return TokenNgramLanguageModel(ngram_scores=scores, order=order, weight=weight)


def build_word_ngram_lm(
    lines: Sequence[str],
    order: int = 3,
    weight: float = 0.8,
) -> WordNgramLanguageModel:
    counts: dict[tuple[str, ...], int] = {}
    for line in lines:
        words = normalize_words(line)
        for index in range(len(words)):
            for length in range(1, min(order, index + 1) + 1):
                key = tuple(words[index + 1 - length : index + 1])
                counts[key] = counts.get(key, 0) + 1
    scores = {
        key: math.log1p(count) * len(key)
        for key, count in counts.items()
    }
    return WordNgramLanguageModel(ngram_scores=scores, order=order, weight=weight)


def load_domain_resources(path: Path | str | None, base_dir: Path | str | None = None) -> dict[str, DomainResources]:
    empty = DomainResources(
        hotwords=(),
        token_ngram_lm=load_token_ngram_lm(None),
        word_ngram_lm=load_word_ngram_lm(None),
    )
    domains = {"default": empty}
    if path is None:
        return domains
    config_path = Path(path)
    if not config_path.is_file():
        return domains
    root = Path(base_dir) if base_dir is not None else config_path.parent
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    for name, config in payload.items():
        domains[str(name)] = DomainResources(
            hotwords=tuple(load_hotwords(resolve_relative_path(config.get("hotwords_file", ""), root))),
            token_ngram_lm=load_token_ngram_lm(
                resolve_relative_path(config.get("token_ngram_lm_file", ""), root),
                weight=float(config.get("token_ngram_lm_weight", 0.0)),
            ),
            word_ngram_lm=load_word_ngram_lm(
                resolve_relative_path(config.get("word_ngram_lm_file", ""), root),
                weight=float(config.get("word_ngram_lm_weight", 0.0)),
            ),
        )
    domains.setdefault("default", empty)
    return domains


def select_domain_resources(domain: str | None, domains: dict[str, DomainResources]) -> tuple[str, DomainResources]:
    key = domain.strip() if domain else "default"
    if key in domains:
        return key, domains[key]
    return "default", domains["default"]


def resolve_relative_path(value: str | Path | None, base_dir: Path) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return base_dir / path


def build_hotword_bias(
    hotwords: Sequence[str],
    token_to_id: dict[str, int],
    score: float = 2.0,
    complete_score: float = 4.0,
) -> HotwordBias:
    sequences = []
    for hotword in hotwords:
        token_ids = tokenize_hotword(hotword, token_to_id)
        if token_ids:
            sequences.append(tuple(token_ids))
    return HotwordBias(
        token_sequences=tuple(dict.fromkeys(sequences)),
        score=score,
        complete_score=complete_score,
    )


def tokenize_hotword(hotword: str, token_to_id: dict[str, int]) -> list[int]:
    normalized = " ".join(hotword.upper().split())
    if not normalized:
        return []
    marker = infer_word_marker(token_to_id)
    piece_text = marker + normalized.replace(" ", marker)
    return greedy_piece_tokenize(piece_text, token_to_id)


def infer_word_marker(token_to_id: dict[str, int]) -> str:
    for piece in token_to_id:
        if piece.endswith("THE") and len(piece) > 3:
            return piece[: -len("THE")]
    for piece in token_to_id:
        if piece.endswith("A") and len(piece) > 1:
            return piece[: -len("A")]
    return " "


def greedy_piece_tokenize(text: str, token_to_id: dict[str, int]) -> list[int]:
    token_ids: list[int] = []
    index = 0
    pieces = sorted(token_to_id, key=len, reverse=True)
    while index < len(text):
        match = next((piece for piece in pieces if text.startswith(piece, index)), None)
        if match is None:
            return []
        token_ids.append(token_to_id[match])
        index += len(match)
    return token_ids


def suffix_prefix_match(tokens: tuple[int, ...], sequence: tuple[int, ...]) -> int:
    max_len = min(len(tokens), len(sequence))
    for length in range(max_len, 0, -1):
        if tokens[-length:] == sequence[:length]:
            return length
    return 0


def token_ids_to_text(token_ids: list[int], id_to_token: dict[int, str]) -> str:
    pieces = [id_to_token[i] for i in token_ids if i in id_to_token]
    text = "".join(pieces)
    text = text.replace("▁", " ").replace("â–", " ").strip()
    return " ".join(text.split())


def normalize_words(text: str) -> list[str]:
    normalized = re.sub(r"[^A-Za-z0-9']+", " ", text.upper())
    return [word for word in normalized.split() if word]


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
    hotwords: Sequence[str] | None = None,
) -> str:
    samples, sample_rate = read_wav(wav_path)
    recognizer = CustomBeamTransducer(
        encoder_path=encoder_path,
        decoder_path=decoder_path,
        joiner_path=joiner_path,
        tokens_path=tokens_path,
    )
    return recognizer.decode_samples(samples, sample_rate, beam_size=beam_size, hotwords=hotwords)
