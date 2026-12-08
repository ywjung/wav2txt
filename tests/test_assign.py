from wav2txt.assign import DEFAULT_SPEAKER, merge, phrases, rename_speakers, smooth_speakers, speaker_for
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


# ---------------------------------------------------------------- 화자 전환 경계 보정


def words_of(text, start, step=0.4):
    """공백으로 나눈 단어를 step초 간격으로 쉼 없이 이어 놓는다."""
    return [Word(w, start + i * step, start + (i + 1) * step) for i, w in enumerate(text.split())]


def speakers_of(utterances):
    return [(u.speaker, u.text) for u in utterances]


def test_phrases_split_on_punctuation_and_pause():
    words = words_of("가 나.", 0.0) + words_of("다 라", 0.8) + words_of("마 바", 2.4)  # 라(1.6) → 마(2.4): 0.8초 쉼
    assert [[words[i].text for i in g] for g in phrases(words)] == [["가", "나."], ["다", "라"], ["마", "바"]]


def test_new_speaker_onset_labeled_as_previous_speaker_is_fixed():
    # A가 문장을 끝내고 쉰 뒤 B가 말하는데, 화자 분리가 B의 처음 1.2초를 A로 붙인 경우
    words = words_of("첫 문장 끝났습니다.", 0.0) + words_of("그 바람에 나의 몸도 겹쳐 쓰러지며 꽃 속으로 묻혀 버렸다.", 1.6)
    turns = [Turn(0.0, 1.2, "A"), Turn(1.6, 2.8, "A"), Turn(2.8, 6.0, "B")]
    assert speakers_of(merge(words, turns, smooth=False)) == [  # 보정 전: B의 첫 세 단어가 A 줄에 붙음
        ("A", "첫 문장 끝났습니다. 그 바람에 나의"),
        ("B", "몸도 겹쳐 쓰러지며 꽃 속으로 묻혀 버렸다."),
    ]
    assert speakers_of(merge(words, turns)) == [
        ("A", "첫 문장 끝났습니다."),
        ("B", "그 바람에 나의 몸도 겹쳐 쓰러지며 꽃 속으로 묻혀 버렸다."),
    ]


def test_sentence_tail_labeled_as_next_speaker_is_fixed():
    words = words_of("아마 제 생각에는 그렇게 해 주시지 않았을까 싶어요.", 0.0) + words_of("네 맞습니다.", 4.0)
    turns = [Turn(0.0, 2.8, "A"), Turn(2.8, 3.6, "B"), Turn(4.0, 4.8, "B")]
    assert speakers_of(merge(words, turns)) == [
        ("A", "아마 제 생각에는 그렇게 해 주시지 않았을까 싶어요."),
        ("B", "네 맞습니다."),
    ]


def test_interjection_in_middle_of_sentence_is_kept():
    # 문장 가운데 끼어든 다른 사람의 말(맞장구 등)은 실제일 수 있으므로 건드리지 않는다
    words = words_of("그래서 이번 분기에는 네 예산을 조금 늘리기로", 0.0)
    turns = [Turn(0.0, 1.2, "A"), Turn(1.2, 1.6, "B"), Turn(1.6, 3.2, "A")]
    assert [s for s, _ in speakers_of(merge(words, turns))] == ["A", "B", "A"]


def test_long_fragment_is_kept_as_real_change():
    # 머리 조각이 앞 화자와 같아도 기준(2초)보다 길면 실제 화자 전환으로 본다
    words = words_of("앞 문장.", 0.0) + words_of("하나 둘 셋 넷 다섯 여섯 일곱 여덟 아홉 열 열하나 열둘 열셋 열넷 열다섯 열여섯", 1.2)
    turns = [Turn(0.0, 0.8, "A"), Turn(1.2, 3.6, "A"), Turn(3.6, 7.6, "B")]  # A 조각 2.4초
    assert [s for s, _ in speakers_of(merge(words, turns))] == ["A", "B"]
    assert speakers_of(merge(words, turns))[0][1].endswith("여섯")


def test_head_fragment_not_matching_previous_speaker_is_kept():
    # 머리 조각 화자(C)가 앞 문장 화자(A)와 다르면 경계 오차 모양이 아니므로 그대로 둔다
    words = words_of("앞 문장.", 0.0) + words_of("잠깐만요 그런데 그 부분은 다시 봐야 합니다.", 1.4)
    turns = [Turn(0.0, 0.8, "A"), Turn(1.4, 2.2, "C"), Turn(2.2, 4.6, "B")]
    assert [s for s, _ in speakers_of(merge(words, turns))] == ["A", "C", "B"]


def test_no_majority_speaker_is_kept():
    words = words_of("앞.", 0.0) + words_of("반반 나뉜 문장 입니다", 0.8)
    turns = [Turn(0.0, 0.4, "A"), Turn(0.8, 1.6, "A"), Turn(1.6, 2.4, "B")]
    assert [s for s, _ in speakers_of(merge(words, turns))] == ["A", "B"]


def test_head_fragment_without_pause_is_kept():
    # 앞 사람이 쉼 없이 다음 문장을 이어 말한 경우("...understand. Do you mean,")는 실제일 수 있어 그대로 둔다
    words = words_of("I didn't quite understand.", 0.0) + words_of("Do you mean like we have the right click menu", 1.6)
    turns = [Turn(0.0, 2.8, "A"), Turn(2.8, 5.6, "B")]  # understand.(1.6) 바로 뒤 Do(1.6): 쉼 0초
    assert [(s, t.split()[0]) for s, t in speakers_of(merge(words, turns))] == [("A", "I"), ("B", "like")]
