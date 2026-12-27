"""단어 확신도: 모델이 고른 토막들의 확률을 단어마다 가장 낮은 값으로 모은다 (모델 없이)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wav2txt.edits import Part, edit_line
from wav2txt.live import LiveSession
from wav2txt.models import Utterance, Word
from wav2txt.terms import Terms
from wav2txt.transcribe import Transcriber, with_confidence, word_confidences


def test_a_word_is_as_sure_as_its_least_sure_piece():
    pieces, scores = ["▁의자", "▁색", "이", "▁다르", "게", "요", "."], [0.9, 0.8, 0.4, 0.95, 0.99, 0.7, 0.6]
    assert word_confidences(pieces, scores, "의자 색이 다르게요.") == [("의자", 0.9), ("색이", 0.4), ("다르게요.", 0.6)]


def test_a_space_on_its_own_belongs_to_the_word_after_it():
    assert word_confidences(["네", "▁", "맞아요"], [0.9, 0.3, 0.8], "네 맞아요") == [("네", 0.9), ("맞아요", 0.3)]


def test_nothing_is_claimed_when_pieces_and_words_do_not_line_up():
    assert word_confidences(["▁네", "▁네"], [0.9, 0.9], "네") == [("네", None)]


def test_words_left_out_of_the_timing_do_not_shift_the_rest():
    known = [("네", 0.9), ("-", 0.1), ("네", 0.4), ("맞아요.", 0.8)]
    timed = [Word("네", 0, 1), Word("네", 1, 2), Word("맞아요.", 2, 3), Word("없는말", 3, 4)]
    assert [w.confidence for w in with_confidence(timed, known)] == [0.9, 0.4, 0.8, None]


class Inputs(dict):
    def to(self, *args, **kwargs):
        return self


class FakeProcessor:
    """조각(행) 둘을 받아쓴 것처럼 답한다. 토막 번호는 vocab의 자리다."""

    vocab = ["<시작>", "<끝>", "▁안녕", "하세요.", "▁네,", "▁", "-"]

    def __init__(self):
        self.tokenizer = SimpleNamespace(
            all_special_ids=[0, 1], convert_ids_to_tokens=lambda ids: [self.vocab[i] for i in ids]
        )

    def apply_transcription_request(self, audio, **kwargs):
        return Inputs(attention_mask=None)

    def decode(self, sequences, skip_special_tokens):
        return ["".join(self.vocab[i] for i in row if i > 1).replace("▁", " ").strip() for row in sequences.tolist()]

    def align_word_timestamps(self, texts, *args, **kwargs):
        words = [w for text in texts for w in text.split() if w != "-"]  # 문장부호만 있는 말은 시간을 재지 않는다
        return [{"text": " ".join(texts), "chunks": [{"text": w, "timestamp": (i, i + 1)} for i, w in enumerate(words)]}]


def test_transcribing_reports_how_sure_the_model_was():
    chosen = torch.tensor([[0, 2, 3, 1, 1], [0, 5, 6, 4, 1]])  # 첫 열은 프롬프트
    probability = torch.tensor([[0.9, 0.5, 0.9, 0.2], [0.9, 0.9, 0.7, 0.9]])
    steps = []
    for step in range(4):
        p = probability[:, step : step + 1]
        logits = ((1 - p) / 6).expand(2, 7).clone().scatter_(1, chosen[:, step + 1 : step + 2], p).log()
        steps.append(logits + 3.0)  # 로짓은 확률의 로그에서 얼마든 밀려 있을 수 있다

    asked = {}

    def generate(**kwargs):
        asked.update(kwargs)
        return SimpleNamespace(sequences=chosen, logits=tuple(steps), alignment_logits=None)

    transcriber = Transcriber.__new__(Transcriber)
    transcriber.processor = FakeProcessor()
    transcriber.model = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32, generate=generate)
    _, words = transcriber._transcribe_window(np.zeros(16000, dtype=np.float32), "ko", "verbatim")
    assert asked["output_logits"] is True
    assert [w.text for w in words] == ["안녕하세요.", "네,"]
    assert [w.confidence for w in words] == pytest.approx([0.5, 0.7])


class Sure(Transcriber):
    def __init__(self):
        self.model = SimpleNamespace(device=SimpleNamespace(type="cpu"))

    def _transcribe_window(self, audio, language, transcript_mode):
        return "", [Word("네", t + 0.2, t + 0.8, 0.6) for t in range(len(audio) // 16000)]


def test_confidence_survives_long_recordings_and_the_microphone():
    noise = (np.random.default_rng(0).standard_normal(100 * 16000) * 0.1).astype(np.float32)
    _, words = Sure().transcribe(noise, window=40)
    assert len(words) > 90 and {w.confidence for w in words} == {0.6}
    session = LiveSession(lambda audio: [Word("네", 0.1, 0.5, 0.6)])
    tone = (0.1 * np.sin(2 * np.pi * 220 * np.arange(2 * 16000) / 16000)).astype(np.float32)
    session.feed(np.concatenate([noise[:16000] * 0.01, tone, noise[:16000] * 0.01]))
    session.finish()
    assert session.words and {w.confidence for w in session.words} == {0.6}


def test_words_fixed_by_a_person_or_the_dictionary_are_not_doubted():
    u = Utterance("화자1", 0, 3, "푸른 가구 맞아요", (Word("푸른", 0, 1, 0.3), Word("가구", 1, 2, 0.4), Word("맞아요", 2, 3, 0.5)))
    fixed = Terms.parse("푸른가구 = 푸른 가구\n").apply([u])[0]
    assert [(w.text, w.confidence) for w in fixed.words] == [("푸른가구", None), ("맞아요", 0.5)]
    assert {w.confidence for w in edit_line(u, [Part("화자1", "푸른 가구 맞아요.")])[0].words} == {None}
    moved = edit_line(u, [Part("화자2", None)])[0]  # 화자만 바꾼 줄의 글자는 아무도 확인하지 않았다
    assert [w.confidence for w in moved.words] == [0.3, 0.4, 0.5]
