import numpy as np

from wav2txt.assign import (
    DEFAULT_SPEAKER,
    fix_sentence_tails,
    mark_overlaps,
    merge,
    overlap_regions,
    phrases,
    reassign_sentences,
    rename_speakers,
    smooth_speakers,
    speaker_for,
    split_long_utterances,
)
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


# ---------------------------------------------------------------- 문장 단위 목소리 확인

VOICE = {"A": np.array([1.0, 0.0]), "B": np.array([0.0, 1.0]), "C": np.array([0.7, 0.7])}


def voice_of(spans):
    """[(시작, 끝, 목소리 벡터)] → embed 함수. 문장 구간과 가장 많이 겹치는 벡터를 돌려준다."""

    def one(start, end):
        best = max(spans, key=lambda s: min(end, s[1]) - max(start, s[0]))
        return np.asarray(best[2], dtype=float)

    return lambda pairs: [one(a, b) for a, b in pairs]


def two_sentences():
    # 문장1(0~1.6초, 마침표로 끝남) / 문장2(2.0~3.6초)
    return [Word("하나", 0.0, 0.5), Word("둘", 0.6, 1.0), Word("셋.", 1.1, 1.6),
            Word("넷", 2.0, 2.5), Word("다섯", 2.6, 3.0), Word("여섯.", 3.1, 3.6)]


def test_reassign_whole_sentence_to_closer_voice():
    words = two_sentences()
    embed = voice_of([(0.0, 1.6, VOICE["A"]), (2.0, 3.6, VOICE["A"])])  # 둘 다 실제로는 A 목소리
    assert reassign_sentences(words, ["A"] * 3 + ["B"] * 3, embed, VOICE) == ["A"] * 6


def test_reassign_unifies_mixed_sentence_to_present_speaker():
    words = two_sentences()
    embed = voice_of([(0.0, 1.6, VOICE["A"]), (2.0, 3.6, VOICE["B"])])
    assert reassign_sentences(words, ["B", "A", "B", "B", "B", "B"], embed, VOICE) == ["A", "A", "A", "B", "B", "B"]


def test_reassign_skips_mixed_sentence_when_voice_points_to_absent_speaker():
    words = two_sentences()
    embed = voice_of([(0.0, 1.6, [0.6, 0.8]), (2.0, 3.6, VOICE["B"])])  # 겹친 말: A·B가 섞여 C에 가깝게 나옴
    centroids = {"A": VOICE["A"], "B": np.array([0.0, 1.0]), "C": np.array([0.6, 0.8])}
    speakers = ["A", "B", "A", "B", "B", "B"]
    assert reassign_sentences(words, speakers, embed, centroids) == speakers


def test_reassign_keeps_short_sentences_and_small_margins():
    words = [Word("네.", 0.0, 0.4), Word("좋아요", 1.0, 1.6), Word("그래요.", 1.7, 2.3)]
    # 짧은 문장(0.4초)은 A 목소리가 분명해도 그대로, 긴 문장은 A가 더 가깝지만 차이(약 0.09)가 0.2 미만이라 그대로
    embed = voice_of([(0.0, 0.4, VOICE["A"]), (1.0, 2.3, [0.75, 0.66])])
    assert reassign_sentences(words, ["B", "B", "B"], embed, {"A": VOICE["A"], "B": VOICE["B"]}) == ["B", "B", "B"]
    assert reassign_sentences(words, ["B", "B", "B"], embed, {"A": VOICE["A"], "B": VOICE["B"]}, margin=0.05) == ["B", "A", "A"]


def test_reassign_without_voice_changes_nothing():
    words = two_sentences()
    speakers = ["A"] * 3 + ["B"] * 3
    assert reassign_sentences(words, speakers, lambda pairs: [None] * len(pairs), VOICE) == speakers
    assert reassign_sentences(words, speakers, voice_of([(0, 4, VOICE["A"])]), {}) == speakers


def test_merge_applies_refine_after_smoothing():
    words = two_sentences()
    turns = [Turn(0.0, 1.8, "A"), Turn(1.8, 3.8, "B")]
    embed = voice_of([(0.0, 1.6, VOICE["A"]), (2.0, 3.6, VOICE["A"])])
    utts = merge(words, turns, refine=lambda ws, sp: reassign_sentences(ws, sp, embed, VOICE))
    assert [(u.speaker, u.text) for u in utts] == [("A", "하나 둘 셋. 넷 다섯 여섯.")]


def _brute_force_speaker(word, turns):
    """모든 구간을 훑는 원래 방식 (TurnIndex가 같은 답을 내는지 비교용)."""
    from wav2txt.assign import DEFAULT_SPEAKER, _distance, _overlap

    if not turns:
        return DEFAULT_SPEAKER
    best = max(turns, key=lambda t: _overlap(word.start, word.end, t.start, t.end))
    if _overlap(word.start, word.end, best.start, best.end) > 0:
        return best.speaker
    middle = (word.start + word.end) / 2
    return min(turns, key=lambda t: _distance(middle, t)).speaker


def test_turn_index_matches_scanning_every_turn():
    import random

    from wav2txt.assign import TurnIndex

    rng = random.Random(7)
    for _ in range(100):
        turns, t = [], rng.choice([0.0, 0.5])
        for _ in range(rng.randrange(0, 30)):
            t += rng.choice([0, 0.5, rng.uniform(0, 3)])
            d = rng.choice([0.5, 1.0, rng.uniform(0.1, 20)])
            turns.append(Turn(t, t + d, f"S{rng.randrange(4)}"))
            t += d - (rng.uniform(0, d) if rng.random() < 0.2 else 0)  # 가끔 겹치는 구간
        if rng.random() < 0.3:
            rng.shuffle(turns)
        index = TurnIndex(turns)
        for _ in range(100):  # 구간 안·경계·빈 곳·길이 0인 단어, 같은 점수(앞 구간을 고름)까지
            a = rng.choice([round(rng.uniform(-2, t + 3), 1), rng.uniform(-2, t + 3)])
            word = Word("x", a, a + rng.choice([0, 0.1, 0.5, rng.uniform(0, 3)]))
            assert index.speaker_for(word) == _brute_force_speaker(word, turns)


def test_merge_stays_fast_for_a_three_hour_meeting():
    import time

    words = [Word(f"w{i}.", i / 3, i / 3 + 0.25) for i in range(3 * 3 * 3600)]  # 3시간, 초당 3단어
    turns = [Turn(s, s + 2.8, f"S{k % 4}") for k, s in enumerate(range(0, 3 * 3600, 3))]
    started = time.perf_counter()
    utterances = merge(words, turns)
    assert time.perf_counter() - started < 3.0  # 모든 구간을 훑던 방식은 10초 넘게 걸렸다
    assert len(utterances) > 3000


def test_overlap_regions_are_only_the_shared_time_per_speaker():
    speech = [Turn(0.0, 10.0, "A"), Turn(4.0, 6.0, "B"), Turn(5.0, 7.0, "C"), Turn(12.0, 13.0, "B")]
    assert overlap_regions(speech) == [
        Turn(4.0, 7.0, "A"),  # A는 B·C와 4~7초 함께 말함
        Turn(4.0, 6.0, "B"),
        Turn(5.0, 7.0, "C"),
    ]
    assert overlap_regions([Turn(0.0, 5.0, "A"), Turn(5.0, 8.0, "B")]) == []  # 맞닿기만 하면 겹침 아님
    assert overlap_regions([]) == []


def test_utterance_is_marked_only_for_long_enough_overlap_by_someone_else():
    regions = overlap_regions([Turn(0.0, 10.0, "A"), Turn(2.0, 3.5, "B"), Turn(8.0, 8.4, "C")])
    utts = [Utterance("A", 0.0, 10.0, "길게 말함"), Utterance("D", 20.0, 21.0, "따로")]

    marked = mark_overlaps(utts, regions, min_seconds=1.0)

    assert marked[0].overlap == ("B",)  # B 1.5초는 표시, C 0.4초는 짧아 뺌
    assert marked[1].overlap == ()
    assert mark_overlaps(utts, regions, min_seconds=0.3)[0].overlap == ("B", "C")
    assert mark_overlaps(utts, []) == utts


def test_overlap_already_transcribed_as_its_own_utterance_is_not_marked():
    # B의 말이 따로 받아써져 B 발화가 되면, A 발화들은 그 시간을 포함하지 않는다
    regions = overlap_regions([Turn(0.0, 10.0, "A"), Turn(4.0, 6.0, "B")])
    utts = [Utterance("A", 0.0, 3.9, "앞"), Utterance("B", 4.0, 6.0, "네 맞아요"), Utterance("A", 6.1, 10.0, "뒤")]
    assert [u.overlap for u in mark_overlaps(utts, regions)] == [(), ("A",), ()]


def test_content_fragment_inside_sentence_is_fixed():
    # 전화 녹음: 한 사람의 인사 가운데 한 단어가 다른 사람으로 잡힌 경우 (A-B-A, 맞장구 아님)
    words = words_of("안녕하십니까 에스투비 홍길동입니다 무엇을 도와드릴까요?", 0.0)
    turns = [Turn(0.0, 0.8, "A"), Turn(0.8, 1.6, "B"), Turn(1.6, 3.2, "A")]
    assert speakers_of(merge(words, turns)) == [("A", "안녕하십니까 에스투비 홍길동입니다 무엇을 도와드릴까요?")]


def test_backchannel_or_long_fragment_inside_sentence_is_kept():
    words = words_of("그래서 이번 분기에는 네, 예산을 조금 늘리기로", 0.0)
    turns = [Turn(0.0, 1.2, "A"), Turn(1.2, 1.6, "B"), Turn(1.6, 3.2, "A")]
    assert [s for s, _ in speakers_of(merge(words, turns))] == ["A", "B", "A"]  # 맞장구 '네,'
    words = words_of("그래서 이번 분기에는 예산 조정 회의를 다시 하자고 했고 결론은", 0.0)
    turns = [Turn(0.0, 1.2, "A"), Turn(1.2, 2.6, "B"), Turn(2.6, 4.4, "A")]
    assert [s for s, _ in speakers_of(merge(words, turns))] == ["A", "B", "A"]  # 1초보다 긴 조각


def test_fragment_across_sentence_end_is_kept():
    words = words_of("이 날짜가 아니라는 말씀이시죠?", 0.0) + words_of("하루가 뒤로 더 밀렸어야", 2.0)
    turns = [Turn(0.0, 2.0, "A"), Turn(2.0, 2.4, "B"), Turn(2.4, 2.8, "A"), Turn(2.8, 4.0, "B")]
    # 물음표 뒤는 다른 문장이므로 A-B-A가 문장 가운데가 아니다 → '하루가'는 B, '뒤로'는 짧은 머리 조각 규칙 대상 아님
    assert speakers_of(merge(words, turns))[0] == ("A", "이 날짜가 아니라는 말씀이시죠?")


def test_drop_trailing_commas():
    from wav2txt.assign import drop_trailing_commas

    u = Utterance("화자1", 0.0, 1.0, "네, 알겠습니다,", words=tuple(words_of("네, 알겠습니다,", 0.0)))
    (fixed,) = drop_trailing_commas([u])
    assert fixed.text == "네, 알겠습니다" and fixed.words[-1].text == "알겠습니다" and fixed.words[0].text == "네,"
    keep = Utterance("화자1", 0.0, 1.0, "네.")
    assert drop_trailing_commas([keep]) == [keep]


def test_inside_fragment_with_three_speakers_is_kept():
    # 셋 이상이 섞인 문장은 겹쳐 주고받는 중일 수 있어 건드리지 않는다 (AMI ES2004a)
    words = words_of("as you can see the quality of the work today is", 0.0)
    turns = [Turn(0.0, 1.6, "A"), Turn(1.6, 2.0, "B"), Turn(2.0, 3.6, "A"), Turn(3.6, 4.4, "C")]
    assert [s for s, _ in speakers_of(merge(words, turns))] == ["A", "B", "A", "C"]


def test_short_tail_of_a_sentence_goes_to_its_main_speaker():
    words = [Word("그러면", 0.0, 0.5), Word("유찰사유", 0.5, 1.2), Word("등록", 1.2, 1.5)]
    assert fix_sentence_tails(words, ["A", "A", "B"]) == ["A", "A", "A"]
    reply = [*words[:2], Word("네.", 1.2, 1.5)]
    assert fix_sentence_tails(reply, ["A", "A", "B"]) == ["A", "A", "B"]  # 맞장구는 상대의 말일 수 있다
    long_tail = [*words[:2], Word("등록하겠습니다", 1.2, 2.3)]
    assert fix_sentence_tails(long_tail, ["A", "A", "B"]) == ["A", "A", "B"]
    assert fix_sentence_tails([Word("아", 0, 0.2), Word("선생님", 0.2, 0.8)], ["A", "B"]) == ["A", "B"]  # 앞부분이 더 짧다
    assert fix_sentence_tails(words, ["A", "B", "C"]) == ["A", "B", "C"]
    paused = [*words[:2], Word("등록", 2.0, 2.3)]  # 쉬었다 한 말은 다른 문장
    assert fix_sentence_tails(paused, ["A", "A", "B"]) == ["A", "A", "B"]


def line(*words):
    return Utterance("화자1", words[0].start, words[-1].end, " ".join(w.text for w in words), tuple(words))


def test_long_silence_starts_a_new_line():
    first, second = Word("끝입니다.", 0.0, 1.0), Word("다시", 61.0, 61.5)
    parts = split_long_utterances([line(first, second)])
    assert [(u.speaker, u.start, u.end, u.text) for u in parts] == [
        ("화자1", 0.0, 1.0, "끝입니다."), ("화자1", 61.0, 61.5, "다시"),
    ]
    near = line(first, Word("이어서", 5.5, 6.0))  # 4.5초 쉼은 한 줄
    assert split_long_utterances([near]) == [near]


def test_long_monologue_is_cut_at_sentence_ends():
    # 1초짜리 단어 200개, 10단어마다 문장 끝
    words = [Word(f"단어{i}." if i % 10 == 9 else f"단어{i}", i, i + 1.0) for i in range(200)]
    parts = split_long_utterances([line(*words)])
    assert [w for u in parts for w in u.words] == words  # 잃어버리거나 겹친 단어가 없다
    assert all(u.end - u.start <= 60 and u.text.endswith(".") for u in parts)
    assert len(parts) == 4


def test_long_line_without_punctuation_is_cut_at_a_pause_or_kept():
    paused = [Word("말", i + (0.6 if i >= 40 else 0), i + (1.6 if i >= 40 else 1.0)) for i in range(80)]
    assert [len(u.words) for u in split_long_utterances([line(*paused)])] == [40, 40]
    nonstop = line(*[Word("말", i, i + 1.0) for i in range(80)])
    assert split_long_utterances([nonstop]) == [nonstop]  # 단어 가운데 아무 데서나 자르지 않는다
    no_words = Utterance("화자1", 0.0, 300.0, "단어 시각 없음")
    assert split_long_utterances([no_words]) == [no_words]
