"""[인터넷 필요 · 개발용] 공개 시험 녹음을 받아 정답(화자 구간, 문장)과 함께 samples/testsets/에 만든다.

이 스크립트는 wav2txt를 import하지 않는다(import하면 오프라인 모드가 강제됨).
정확도 측정은 scripts/evaluate.py가 오프라인으로 한다.

받는 자료 (모두 CC BY 4.0, 상업적 이용 가능 · 출처 표기 필요):
  - AMI Meeting Corpus: 실제 영어 회의 녹음 + 사람이 단 화자 구간
      ami-ES2004a: 역할극 회의(4명), ami-EN2002a: 자유 토론(4명, 말 겹침 많음)
      화자 정답: pyannote/AMI-diarization-setup (only_words)
  - VoxConverse (dev): 유튜브 토론·패널·뉴스 영상에서 뽑은 영어 대화 + 사람이 단 화자 구간
      vox-udjij(5명, 9분) · vox-nfqjx(6명, 13분). 원본 영상 저작권은 원래 주인에게 있다 → 내부 시험용으로만 쓴다
      소리·정답: diarizers-community/voxconverse(Hugging Face, 원본 joonson/voxconverse)
  - Zeroth-Korean 시험 세트: 실제 한국인 10명이 읽은 문장
      이 문장들을 이어 붙여 정답을 아는 한국어 대화를 합성한다.
      ko-2spk(2명, 깨끗함) · ko-3spk(3명, 깨끗함) · ko-4spk-noisy(4명, 짧은 말 겹침 + 잡음)
      긴 회의: ko-long-4spk(4명, 약 35분) · ko-long-10spk(10명, 약 62분). 문장을 한 번씩만 써서 같은 소리가 되풀이되지 않는다

사용법:
  uv run --group eval python scripts/fetch_test_audio.py [--only ko-3spk ami-ES2004a] [--ami-minutes 10]
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "samples" / "testsets"
SR = 16000

AMI_AUDIO = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror//amicorpus/{m}/audio/{m}.Mix-Headset.wav"
AMI_RTTM = "https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/{rev}/only_words/rttms/test/{m}.rttm"
AMI_RTTM_REV = "main"
AMI_LICENSE = "CC BY 4.0"
AMI_ATTRIBUTION = (
    "AMI Meeting Corpus (University of Edinburgh 외 AMI Consortium), https://groups.inf.ed.ac.uk/ami/corpus/ · "
    "화자 정답: pyannote/AMI-diarization-setup"
)

VOX_FILE = "dev-00000-of-00005.parquet"  # 녹음 44개 묶음(485MB). 녹음 하나만 받을 수는 없다
VOX_URL = (
    "https://huggingface.co/datasets/diarizers-community/voxconverse/resolve/"
    "3acfa1b45ca4b7419aee999d67d94c617f9c9d47/data/" + VOX_FILE
)
VOX_LICENSE = "CC BY 4.0"
VOX_ATTRIBUTION = (
    "VoxConverse (Chung et al., Oxford VGG), https://github.com/joonson/voxconverse · "
    "원본 유튜브 영상의 저작권은 원래 주인에게 있음 · 내부 시험용"
)

ZEROTH_REPO = "kresnik/zeroth_korean"
ZEROTH_FILE = "data/test-00000-of-00001.parquet"
ZEROTH_REVISION = "1fe937899f828af822293d05e086200946088bdf"
ZEROTH_LICENSE = "CC BY 4.0"
ZEROTH_ATTRIBUTION = (
    "Zeroth-Korean (Lucas Jo @Atlas Guide, Wonkyum Lee @Gridspace), https://www.openslr.org/40/ · "
    "문장을 이어 붙이고 잡음을 더해 대화로 가공함"
)


@dataclass(frozen=True)
class RefTurn:
    speaker: str
    start: float
    end: float
    text: str = ""


@dataclass(frozen=True)
class KoreanSpec:
    name: str
    speakers: int
    minutes: float
    overlap_prob: float
    snr_db: float | None
    seed: int
    description: str
    # True면 문장이 가장 많은 화자 speakers명의 문장을 모두 한 번씩 쓴다(minutes는 무시, 길이는 문장 양으로 정해짐)
    all_sentences: bool = False


KOREAN_SETS = [
    KoreanSpec("ko-2spk", 2, 2.0, 0.0, None, 1, "한국어 2명 대화(합성), 깨끗한 음질"),
    KoreanSpec("ko-3spk", 3, 4.0, 0.0, None, 2, "한국어 3명 대화(합성), 깨끗한 음질"),
    KoreanSpec("ko-4spk-noisy", 4, 5.0, 0.2, 15.0, 3, "한국어 4명 대화(합성), 턴의 20%가 앞말 끝과 짧게 겹침 + 잡음(SNR 15dB)"),
    KoreanSpec("ko-long-4spk", 4, 0, 0.1, None, 11, "한국어 4명 긴 회의(합성, 약 35분), 턴의 10%가 짧게 겹침, 문장 되풀이 없음", True),
    KoreanSpec("ko-long-10spk", 10, 0, 0.1, None, 11, "한국어 10명 긴 회의(합성, 약 62분), 턴의 10%가 짧게 겹침, 문장 되풀이 없음", True),
]
AMI_SETS = {
    "ami-ES2004a": ("ES2004a", "영어 실제 회의(역할극), 4명"),
    "ami-EN2002a": ("EN2002a", "영어 실제 회의(자유 토론), 4명, 말 겹침 많음"),
}
VOX_SETS = {
    "vox-udjij": ("udjij", "영어 실제 대화(유튜브 토론·패널), 5명"),
    "vox-nfqjx": ("nfqjx", "영어 실제 대화(유튜브 토론·패널), 6명"),
}
ALL_SETS = [s.name for s in KOREAN_SETS] + list(AMI_SETS) + list(VOX_SETS)


# ---------------------------------------------------------------- 공통


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  받는 중: {url}", file=sys.stderr)
    req = urllib.request.Request(url, headers={"User-Agent": "wav2txt-testsets"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
        expected = r.headers.get("Content-Length")
    size = tmp.stat().st_size
    if expected and size != int(expected):  # 도중에 끊겨도 urllib은 오류를 내지 않는다
        tmp.unlink()
        raise OSError(f"내려받기가 도중에 끊겼습니다 ({size:,}/{int(expected):,}바이트). 다시 실행하세요: {url}")
    tmp.rename(dest)
    return dest


def to_int16(audio: np.ndarray) -> np.ndarray:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)


def read_wav_float(path_or_bytes) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)  # afconvert가 넣는 FLLR 청크
        sr, data = wavfile.read(path_or_bytes)
    if sr != SR:
        raise ValueError(f"{SR}Hz가 아닌 파일: {sr}Hz")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if data.dtype == np.int16:
        return data.astype(np.float32) / 32768.0
    return data.astype(np.float32)


def write_rttm(path: Path, uri: str, turns: list[RefTurn]) -> None:
    lines = [
        f"SPEAKER {uri} 1 {t.start:.3f} {t.end - t.start:.3f} <NA> <NA> {t.speaker} <NA> <NA>\n"
        for t in turns
        if t.end > t.start
    ]
    path.write_text("".join(lines), encoding="utf-8")


def parse_rttm(text: str) -> list[RefTurn]:
    turns = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0] == "SPEAKER":
            start, dur = float(parts[3]), float(parts[4])
            turns.append(RefTurn(parts[7], start, start + dur))
    return turns


def crop_turns(turns: list[RefTurn], end: float) -> list[RefTurn]:
    return [RefTurn(t.speaker, t.start, min(t.end, end), t.text) for t in turns if t.start < end]


def fmt(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def write_set(out: Path, name: str, audio: np.ndarray, turns: list[RefTurn], meta: dict) -> None:
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    wavfile.write(d / "audio.wav", SR, to_int16(audio))
    write_rttm(d / "reference.rttm", name, turns)
    if any(t.text for t in turns):
        (d / "reference.txt").write_text(
            "".join(f"[{fmt(t.start)} - {fmt(t.end)}] {t.speaker}: {t.text}\n" for t in turns), encoding="utf-8"
        )
    meta = {
        "name": name,
        "duration": round(len(audio) / SR, 2),
        "num_speakers": len({t.speaker for t in turns}),
        "has_text": any(t.text for t in turns),
        **meta,
    }
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shown = d.relative_to(ROOT) if d.is_relative_to(ROOT) else d  # --output이 프로젝트 밖이어도 된다
    print(f"  → {shown}  ({meta['duration']:.0f}초, 화자 {meta['num_speakers']}명)", file=sys.stderr)


# ---------------------------------------------------------------- AMI (실제 회의)


def build_ami(out: Path, name: str, minutes: float) -> None:
    meeting, description = AMI_SETS[name]
    cache = out / "_downloads" / "ami"
    wav = download(AMI_AUDIO.format(m=meeting), cache / f"{meeting}.Mix-Headset.wav")
    rttm = download(AMI_RTTM.format(rev=AMI_RTTM_REV, m=meeting), cache / f"{meeting}.rttm")
    audio = read_wav_float(wav)
    end = min(len(audio) / SR, minutes * 60)
    audio = audio[: int(end * SR)]
    turns = crop_turns(parse_rttm(rttm.read_text()), end)
    write_set(
        out,
        name,
        audio,
        turns,
        {
            "description": f"{description} (앞 {end / 60:.0f}분)",
            "language": "en",
            "kind": "real",
            "license": AMI_LICENSE,
            "attribution": AMI_ATTRIBUTION,
            "source": AMI_AUDIO.format(m=meeting),
        },
    )


# ---------------------------------------------------------------- VoxConverse (유튜브 대화)


def build_voxconverse(out: Path, names: list[str]) -> None:
    import pyarrow.parquet as pq

    path = download(VOX_URL, out / "_downloads" / "voxconverse" / VOX_FILE)
    wanted = {VOX_SETS[n][0] + ".wav": n for n in names}
    table = pq.read_table(path, columns=["audio", "timestamps_start", "timestamps_end", "speakers"])
    for row in table.to_pylist():
        name = wanted.get(row["audio"]["path"])
        if name is None:
            continue
        audio = read_wav_float(io.BytesIO(row["audio"]["bytes"]))
        turns = sorted(
            (RefTurn(spk, s, e) for s, e, spk in zip(row["timestamps_start"], row["timestamps_end"], row["speakers"])),
            key=lambda t: (t.start, t.end),
        )
        write_set(
            out,
            name,
            audio,
            crop_turns(turns, len(audio) / SR),
            {
                "description": f"{VOX_SETS[name][1]} ({len(audio) / SR / 60:.0f}분)",
                "language": "en",
                "kind": "real",
                "license": VOX_LICENSE,
                "attribution": VOX_ATTRIBUTION,
                "source": VOX_URL + f" ({row['audio']['path']})",
            },
        )
        del wanted[row["audio"]["path"]]
    if wanted:
        sys.exit(f"VoxConverse 묶음에 없는 녹음: {sorted(wanted)}")


# ---------------------------------------------------------------- 한국어 (Zeroth 문장으로 대화 합성)


def decode_flac(blobs: dict[str, bytes]) -> dict[str, np.ndarray]:
    """FLAC → 16kHz WAV. macOS 내장 afconvert, 없으면(Linux) 설치된 ffmpeg를 쓴다.
    개발용 단계라 추가 라이브러리를 쓰지 않는다. (이 스크립트는 네트워크를 써야 해서 wav2txt 패키지를 import하지 않는다)"""
    afconvert, ffmpeg = shutil.which("afconvert"), shutil.which("ffmpeg")
    if afconvert is None and ffmpeg is None:
        sys.exit("afconvert(macOS)나 ffmpeg가 없습니다. FLAC을 풀 수 없습니다.")
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        for key, blob in blobs.items():
            src, dst = Path(tmp) / f"{key}.flac", Path(tmp) / f"{key}.wav"
            src.write_bytes(blob)
            if afconvert:
                cmd = [afconvert, "-f", "WAVE", "-d", f"LEI16@{SR}", str(src), str(dst)]
            else:
                cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
                       "-ar", str(SR), "-c:a", "pcm_s16le", str(dst)]
            subprocess.run(cmd, check=True)
            result[key] = read_wav_float(io.BytesIO(dst.read_bytes()))
    return result


def trim_silence(audio: np.ndarray, frame: int = 320, rel_db: float = -35.0) -> np.ndarray:
    """앞뒤 무음을 잘라 정답 구간이 실제 발화와 맞도록 한다."""
    n = len(audio) // frame
    if n == 0:
        return audio
    rms = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    voiced = np.flatnonzero(20 * np.log10(rms / rms.max()) > rel_db)
    if len(voiced) == 0:
        return audio
    start = max(voiced[0] - 2, 0) * frame
    end = min(voiced[-1] + 3, n) * frame
    return audio[start:end]


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spectrum))
    f[0] = 1
    noise = np.fft.irfft(spectrum / np.sqrt(f), n)
    return (noise / (np.std(noise) + 1e-12)).astype(np.float32)


def compose_conversation(
    utterances: dict[str, list[tuple[np.ndarray, str]]],
    minutes: float,
    overlap_prob: float,
    snr_db: float | None,
    seed: int,
) -> tuple[np.ndarray, list[RefTurn]]:
    """화자별 발화 목록을 대화처럼 배치한다. 같은 화자가 연달아 말하지 않게 하고,
    화자마다 음량을 다르게, 일부는 앞 사람 말 끝과 겹치게 한다. 정답 구간을 함께 돌려준다."""
    rng = np.random.default_rng(seed)
    speakers = list(utterances)
    queues = {s: list(rng.permutation(len(utterances[s]))) for s in speakers}
    gain = {s: 10 ** (rng.uniform(-26, -18) / 20) for s in speakers}
    target = minutes * 60

    placed: list[tuple[int, np.ndarray, RefTurn]] = []
    cursor, prev, prev_len = 0.0, None, 0.0
    while cursor < target and any(queues.values()):
        choices = [s for s in speakers if queues[s] and s != prev] or [s for s in speakers if queues[s]]
        spk = choices[rng.integers(len(choices))]
        clip, text = utterances[spk][queues[spk].pop()]
        clip = clip / (np.sqrt(np.mean(clip**2)) + 1e-9) * gain[spk]
        if prev is not None and rng.random() < overlap_prob:
            start = cursor - min(rng.uniform(0.3, 1.0), prev_len / 2)
        else:
            start = cursor + (rng.uniform(0.15, 0.8) if prev is not None else 0.5)
        start = max(start, 0.0)
        dur = len(clip) / SR
        placed.append((int(start * SR), clip, RefTurn(spk, start, start + dur, text)))
        cursor, prev, prev_len = start + dur, spk, dur

    total = int((cursor + 0.8) * SR)
    mix = np.zeros(total, dtype=np.float32)
    for offset, clip, _ in placed:
        mix[offset : offset + len(clip)] += clip
    if snr_db is not None:
        speech_rms = np.sqrt(np.mean(mix[mix != 0] ** 2))
        mix += pink_noise(total, rng) * speech_rms / (10 ** (snr_db / 20))
    peak = np.abs(mix).max()
    if peak > 0.95:
        mix *= 0.95 / peak
    return mix, [t for _, _, t in placed]


def load_zeroth(out: Path) -> dict[int, list[tuple[str, bytes, str]]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        ZEROTH_REPO,
        ZEROTH_FILE,
        repo_type="dataset",
        revision=ZEROTH_REVISION,
        local_dir=out / "_downloads" / "zeroth_korean",
    )
    by_speaker: dict[int, list[tuple[str, bytes, str]]] = {}
    for row in pq.read_table(path, columns=["id", "speaker_id", "audio", "text"]).to_pylist():
        by_speaker.setdefault(row["speaker_id"], []).append((row["id"], row["audio"]["bytes"], row["text"].strip()))
    return by_speaker


def build_korean(out: Path, spec: KoreanSpec, zeroth: dict[int, list[tuple[str, bytes, str]]]) -> None:
    rng = np.random.default_rng(spec.seed)
    ranked = sorted(zeroth, key=lambda s: len(zeroth[s]), reverse=True)
    if spec.all_sentences:  # 긴 회의: 문장이 가장 많은 화자들의 문장을 모두 쓴다
        chosen = [int(s) for s in ranked[: spec.speakers]]
        per_speaker = max(len(zeroth[s]) for s in chosen)
    else:
        chosen = [int(s) for s in rng.choice(ranked[: max(spec.speakers + 2, 6)], spec.speakers, replace=False)]
        # 대화에 필요한 만큼만 디코딩한다(발화 평균 약 9초)
        per_speaker = int(spec.minutes * 60 / 8 / spec.speakers) + 4
    blobs, texts = {}, {}
    for spk in chosen:
        for uid, blob, text in zeroth[spk][:per_speaker]:
            blobs[uid], texts[uid] = blob, (spk, text)
    decoded = decode_flac(blobs)
    utterances: dict[str, list[tuple[np.ndarray, str]]] = {}
    for uid, audio in decoded.items():
        spk, text = texts[uid]
        utterances.setdefault(f"zeroth_{spk}", []).append((trim_silence(audio), text))
    minutes = float("inf") if spec.all_sentences else spec.minutes
    mix, turns = compose_conversation(utterances, minutes, spec.overlap_prob, spec.snr_db, spec.seed)
    write_set(
        out,
        spec.name,
        mix,
        turns,
        {
            "description": spec.description,
            "language": "ko",
            "kind": "synthetic",
            "license": ZEROTH_LICENSE,
            "attribution": ZEROTH_ATTRIBUTION,
            "source": f"https://huggingface.co/datasets/{ZEROTH_REPO} @ {ZEROTH_REVISION}",
            "zeroth_speakers": chosen,
            "overlap_prob": spec.overlap_prob,
            "snr_db": spec.snr_db,
            "seed": spec.seed,
        },
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--only", nargs="+", choices=ALL_SETS, help="일부 세트만 만든다")
    ap.add_argument("--ami-minutes", type=float, default=10.0, help="AMI 회의에서 앞부분 몇 분만 쓸지 (기본 10)")
    args = ap.parse_args(argv)

    wanted = args.only or ALL_SETS
    args.output.mkdir(parents=True, exist_ok=True)
    zeroth = None
    for spec in KOREAN_SETS:
        if spec.name in wanted:
            print(f"[{spec.name}] {spec.description}", file=sys.stderr)
            zeroth = zeroth or load_zeroth(args.output)
            build_korean(args.output, spec, zeroth)
    for name in AMI_SETS:
        if name in wanted:
            print(f"[{name}] {AMI_SETS[name][1]}", file=sys.stderr)
            build_ami(args.output, name, args.ami_minutes)
    vox = [n for n in VOX_SETS if n in wanted]
    if vox:
        print(f"[{', '.join(vox)}] VoxConverse", file=sys.stderr)
        build_voxconverse(args.output, vox)
    print("완료. 정확도 측정: uv run --group eval python scripts/evaluate.py", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
