"""[오프라인 · 개발용] samples/testsets/의 시험 녹음으로 wav2txt의 정확도를 잰다.

scripts/fetch_test_audio.py로 받은 세트마다 실제 제품 경로(Wav2TxtPipeline)를 두 번 돌린다.
  - auto  : 화자 수를 알려주지 않음 (기본 사용법)
  - known : 정답 화자 수를 --num-speakers로 알려줌

지표
  - DER: 화자 분리 오류율 = (놓친 말 + 없는 말 + 화자 혼동) / 전체 말 시간.
         pyannote 관례대로 여유 구간(collar) 0초, 말 겹침 포함으로 엄격하게 잰다.
  - 단어 화자 정확도: 받아쓴 단어의 가운데 시점에 실제로 말하던 사람과, 결과에 붙은 화자가 같은 비율.
         (결과 화자 이름은 DER 계산의 최적 대응으로 정답 화자에 맞춘다.) TXT를 읽는 사람이 체감하는 정확도에 가깝다.
  - CER: 글자 오류율(한국어 세트). 공백·문장부호를 빼고 비교한다.
         정답은 숫자를 한글로 읽어 적었고("오 쩜 구") 모델은 숫자로 쓰므로("5.9") 실제보다 조금 높게 나온다.

화면에서 듣고 고친 대본(wav2txt-ui --references)도 같은 모양의 폴더라 --sets로 잴 수 있다.

사용법:
  uv run --group eval python scripts/evaluate.py [--only ko-3spk] [--modes auto known] [--device auto]
  uv run python scripts/evaluate.py --sets samples/calls --modes auto --terms terms.txt
결과: samples/testsets/REPORT.md, results.json, 세트별 hyp-<mode>.txt / .rttm
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import wav2txt  # noqa: F401  (import 시 오프라인 환경변수 강제)
from wav2txt.audio import load_audio
from wav2txt.offline import block_network, find_models, resolve_model_dir
from wav2txt.pipeline import Options, Result, Wav2TxtPipeline
from wav2txt.references import KIND as CORRECTED
from wav2txt.terms import Terms, TermsError, load_terms

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETS = ROOT / "samples" / "testsets"
MODES = ["auto", "known"]


# ---------------------------------------------------------------- 정답 읽기


def read_rttm(path: Path) -> list[tuple[str, float, float]]:
    turns = []
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) >= 8 and p[0] == "SPEAKER":
            start, dur = float(p[3]), float(p[4])
            turns.append((p[7], start, start + dur))
    return turns


def read_reference_text(path: Path) -> str:
    if not path.exists():
        return ""
    return " ".join(line.split(": ", 1)[1] for line in path.read_text(encoding="utf-8").splitlines() if ": " in line)


# ---------------------------------------------------------------- 지표


def normalize_chars(text: str) -> str:
    return re.sub(r"[\W_]", "", text.lower())


def edit_distance(a: str, b: str) -> int:
    """레벤시테인 거리. 비트 병렬 방식(Myers/Hyyrö)이라 글자 수만 번 큰 정수 연산으로 끝난다.

    표를 칸마다 채우는 방식은 글자 수의 제곱이라 1시간 대화(약 2만 5천 자)에서 몇 분이 걸렸다. 답은 같다.
    """
    if len(a) < len(b):
        a, b = b, a
    m = len(b)
    if m == 0:
        return len(a)
    positions: dict[str, int] = {}
    for i, ch in enumerate(b):
        positions[ch] = positions.get(ch, 0) | (1 << i)
    mask, top = (1 << m) - 1, 1 << (m - 1)
    pv, mv, score = mask, 0, m
    for ch in a:
        eq = positions.get(ch, 0)
        xv = eq | mv
        xh = ((((eq & pv) + pv) & mask) ^ pv) | eq
        ph = (mv | ~(xh | pv)) & mask
        mh = pv & xh
        if ph & top:
            score += 1
        elif mh & top:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = (mh | ~(xv | ph)) & mask
        mv = ph & xv
    return score


def cer(reference: str, hypothesis: str) -> float | None:
    ref, hyp = normalize_chars(reference), normalize_chars(hypothesis)
    if not ref:
        return None
    return edit_distance(ref, hyp) / len(ref)


def annotation(turns: list[tuple[str, float, float]]):
    from pyannote.core import Annotation, Segment

    ann = Annotation()
    for i, (spk, start, end) in enumerate(turns):
        if end > start:
            ann[Segment(start, end), i] = spk
    return ann


def diarization_scores(ref_turns, hyp_turns, duration: float) -> tuple[dict, dict]:
    from pyannote.core import Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    ref, hyp = annotation(ref_turns), annotation(hyp_turns)
    uem = Timeline([Segment(0, duration)])
    metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    detail = metric(ref, hyp, uem=uem, detailed=True)
    total = detail["total"] or 1.0
    scores = {
        "der": detail["diarization error rate"],
        "missed": detail["missed detection"] / total,
        "false_alarm": detail["false alarm"] / total,
        "confusion": detail["confusion"] / total,
    }
    mapping = metric.optimal_mapping(ref, hyp, uem=uem) if len(hyp) else {}
    return scores, mapping


def word_speaker_accuracy(result: Result, ref_turns, mapping: dict) -> tuple[float | None, int]:
    correct = counted = 0
    for utt in result.utterances:
        mapped = mapping.get(utt.speaker)
        for w in utt.words:
            mid = (w.start + w.end) / 2
            active = {spk for spk, s, e in ref_turns if s <= mid < e}
            if not active:
                continue  # 정답상 아무도 말하지 않는 시점(경계 오차 등)은 세지 않는다
            counted += 1
            correct += mapped in active
    return (correct / counted if counted else None), counted


# ---------------------------------------------------------------- 실행


def evaluate_set(pipeline: Wav2TxtPipeline, set_dir: Path, modes: list[str], terms: Terms | None = None) -> list[dict]:
    meta = json.loads((set_dir / "meta.json").read_text(encoding="utf-8"))
    audio = load_audio(set_dir / "audio.wav")
    ref_turns = read_rttm(set_dir / "reference.rttm")
    ref_text = read_reference_text(set_dir / "reference.txt")
    rows = []
    for mode in modes:
        options = Options(
            language=meta["language"],
            num_speakers=meta["num_speakers"] if mode == "known" else None,
        )
        t = time.perf_counter()
        result = pipeline.run(audio, options)
        wall = time.perf_counter() - t
        if result.warnings:  # 화자 분리가 실패한 결과를 점수로 남기지 않는다
            raise RuntimeError(f"{meta['name']} ({mode}): {' / '.join(result.warnings)}")
        hyp_turns = [(turn.speaker, turn.start, turn.end) for turn in result.turns]
        scores, mapping = diarization_scores(ref_turns, hyp_turns, result.duration)
        wacc, nwords = word_speaker_accuracy(result, ref_turns, mapping)
        if meta["kind"] == CORRECTED:  # 정답의 시간이 모델이 구한 단어 시간이라 놓친 말과 없는 말은 잴 수 없다
            scores |= dict.fromkeys(("der", "missed", "false_alarm"))
        hyp_text = " ".join(u.text for u in result.utterances)
        fixed_text = " ".join(u.text for u in terms.apply(result.utterances)) if terms else None
        processing = result.timings.get("transcribe", 0.0) + result.timings.get("diarize", 0.0)

        (set_dir / f"hyp-{mode}.txt").write_text(result.txt, encoding="utf-8")
        (set_dir / f"hyp-{mode}.rttm").write_text(
            "".join(
                f"SPEAKER {meta['name']} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>\n" for spk, s, e in hyp_turns
            ),
            encoding="utf-8",
        )
        row = {
            "set": meta["name"],
            "description": meta["description"],
            "kind": meta["kind"],
            "language": meta["language"],
            "duration": result.duration,
            "ref_speakers": meta["num_speakers"],
            "mode": mode,
            "hyp_speakers": len({spk for spk, _, _ in hyp_turns}),
            **scores,
            "word_speaker_accuracy": wacc,
            "words": nwords,
            "cer": cer(ref_text, hyp_text) if ref_text else None,
            "cer_terms": cer(ref_text, fixed_text) if ref_text and fixed_text is not None else None,
            "transcribe_s": result.timings.get("transcribe"),
            "diarize_s": result.timings.get("diarize"),
            "wall_s": wall,
            "rtf": processing / result.duration if result.duration else None,
        }
        rows.append(row)
        print(
            f"  {mode:5s} 화자 {row['hyp_speakers']}/{row['ref_speakers']}  DER {pct(row['der'])}  "
            f"단어 화자 {pct(wacc)}  CER {pct(row['cer'])}  용어 사전 뒤 CER {pct(row['cer_terms'])}  처리 {processing:.1f}초",
            file=sys.stderr,
        )
    return rows


def pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def render_report(rows: list[dict], load_timings: dict, device: str) -> str:
    public = [r for r in rows if r["kind"] != CORRECTED]
    lines = [
        "# wav2txt 공개 시험 녹음 평가" if public else "# wav2txt 고친 대본으로 잰 정확도",
        "",
        f"- 실행: {time.strftime('%Y-%m-%d %H:%M')} · 장치 {device} · 모델 불러오기 "
        + ", ".join(f"{k} {v:.1f}초" for k, v in load_timings.items()),
        "- auto = 화자 수 자동 추정, known = 정답 화자 수를 알려줌",
        "- DER: collar 0초, 말 겹침 포함(엄격). 낮을수록 좋음. 놓침/오탐/혼동은 전체 말 시간 대비 비율",
        "- 단어 화자: 단어마다 붙은 화자가 실제 화자와 같은 비율. 높을수록 좋음",
        "- CER: 한국어 글자 오류율(공백·부호 제외)." + (" 정답이 숫자를 한글로 적어 실제보다 다소 높게 나옴" if public else ""),
        "- 사전 CER: 용어 사전(--terms)으로 고친 뒤의 글자 오류율",
        "- RTF: 처리 시간 ÷ 녹음 길이(모델 불러오기 제외). 0.1이면 10분 녹음을 1분에 처리",
        "",
        "| 세트 | 설명 | 길이 | 모드 | 화자(추정/정답) | DER | 놓침 | 오탐 | 혼동 | 단어 화자 | CER | 사전 CER | RTF |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['set']} | {r['description']} | {r['duration'] / 60:.1f}분 | {r['mode']} | "
            f"{r['hyp_speakers']}/{r['ref_speakers']} | {pct(r['der'])} | {pct(r['missed'])} | "
            f"{pct(r['false_alarm'])} | {pct(r['confusion'])} | {pct(r['word_speaker_accuracy'])} | "
            f"{pct(r['cer'])} | {pct(r.get('cer_terms'))} | {r['rtf'] or 0:.3f} |"
        )
    if len(public) < len(rows):
        lines += [
            "",
            "고친 대본의 정답은 이 프로그램이 받아쓴 것을 사람이 듣고 고친 것이다. 고치면서 놓친 오류는 맞은 것으로 세므로 실제 오류율은 이보다 높을 수 있다. "
            "DER은 재지 않는다(정답의 시간도 모델이 구한 단어 시간이다).",
        ]
    lines += [] if not public else [
        "",
        "출처: AMI Meeting Corpus (CC BY 4.0), Zeroth-Korean (CC BY 4.0), VoxConverse (CC BY 4.0, 원본 유튜브 영상 저작권은 원래 주인에게 있어 내부 시험용). "
        "한국어 세트는 낭독 문장을 이어 붙인 합성 대화이다.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", type=Path, default=DEFAULT_SETS)
    ap.add_argument("--only", nargs="+", help="일부 세트만 평가")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--terms", help="이 용어 사전으로 고친 뒤의 글자 오류율도 잰다")
    args = ap.parse_args(argv)

    all_dirs = sorted(p.parent for p in args.sets.glob("*/meta.json"))
    set_dirs = [d for d in all_dirs if not args.only or d.name in args.only]
    if not set_dirs:
        sys.exit(f"평가할 세트가 없습니다: {args.sets} (먼저 scripts/fetch_test_audio.py 실행)")

    try:
        terms = load_terms(args.terms) if args.terms else None
    except TermsError as err:
        sys.exit(str(err))
    block_network()
    pipeline = Wav2TxtPipeline(find_models(resolve_model_dir(args.model_dir)), device=args.device)
    load_timings = pipeline.load(lambda m: print(f"[eval] {m}", file=sys.stderr))

    rows = []
    for d in set_dirs:
        print(f"[{d.name}]", file=sys.stderr)
        rows.extend(evaluate_set(pipeline, d, args.modes, terms))

    results = args.sets / "results.json"
    if results.is_file():  # 일부 세트나 모드만 평가했으면 나머지의 지난 결과는 남긴다
        done = {(d.name, mode) for d in set_dirs for mode in args.modes}
        left = {(d.name, mode) for d in all_dirs for mode in MODES} - done
        kept = [r for r in json.loads(results.read_text(encoding="utf-8")) if (r["set"], r["mode"]) in left]
        rows = sorted(kept + rows, key=lambda r: (r["set"], r["mode"]))
    results.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = render_report(rows, load_timings, str(pipeline.device))
    (args.sets / "REPORT.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
