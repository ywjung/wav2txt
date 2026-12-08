from wav2txt.assign import DEFAULT_SPEAKER, merge, rename_speakers, speaker_for
from wav2txt.models import Turn, Utterance, Word

TURNS = [Turn(0.0, 2.0, "A"), Turn(2.0, 4.0, "B"), Turn(6.0, 8.0, "A")]


def test_word_inside_one_turn():
    assert speaker_for(Word("안녕", 0.5, 1.0), TURNS) == "A"


def test_word_on_boundary_goes_to_larger_overlap():
    assert speaker_for(Word("네", 1.8, 2.5), TURNS) == "B"  # A와 0.2초, B와 0.5초 겹침


def test_word_in_gap_goes_to_nearest_turn():
    assert speaker_for(Word("음", 4.2, 4.6), TURNS) == "B"  # 중앙 4.4 → B 끝(4.0)이 가장 가까움
    assert speaker_for(Word("자", 5.5, 5.9), TURNS) == "A"  # 중앙 5.7 → A 시작(6.0)이 가장 가까움


def test_no_turns_uses_default_speaker():
    assert speaker_for(Word("혼자", 0.0, 1.0), []) == DEFAULT_SPEAKER


def test_merge_groups_consecutive_words_and_splits_on_change():
    words = [
        Word("안녕하세요", 0.1, 0.8),
        Word("반갑습니다", 0.9, 1.7),
        Word("네", 2.2, 2.5),
        Word("좋아요", 2.6, 3.4),
        Word("그럼", 6.1, 6.5),
    ]
    assert merge(words, TURNS) == [
        Utterance("A", 0.1, 1.7, "안녕하세요 반갑습니다"),
        Utterance("B", 2.2, 3.4, "네 좋아요"),
        Utterance("A", 6.1, 6.5, "그럼"),
    ]


def test_merge_sorts_words_and_skips_blank_text():
    words = [Word("둘", 1.0, 1.5), Word(" ", 0.6, 0.7), Word("하나", 0.1, 0.5)]
    assert merge(words, TURNS) == [Utterance("A", 0.1, 1.5, "하나 둘")]


def test_merge_without_words_is_empty():
    assert merge([], TURNS) == []


def test_rename_speakers_by_first_appearance():
    utterances = [
        Utterance("SPEAKER_01", 0, 1, "a"),
        Utterance("SPEAKER_00", 1, 2, "b"),
        Utterance("SPEAKER_01", 2, 3, "c"),
    ]
    assert [u.speaker for u in rename_speakers(utterances)] == ["화자1", "화자2", "화자1"]
