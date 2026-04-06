#!/usr/bin/env python3
"""
Advanced Bark Voice Cloner + Long-Form Renderer

This script does two main jobs:
1) clone: build a Bark-compatible history prompt (.npz) from a reference WAV
2) speak/batch: render text using that voice with chunking, retries, loudness control,
   silence insertion, metadata export, and optional playback.

Notes
-----
This is a practical Bark cloning workflow built around the common community setup that
uses HuBERT + tokenizer checkpoints to derive semantic tokens from a reference voice.
You will need compatible checkpoints and Bark installed.

Typical install:
    pip install bark sounddevice torchaudio scipy numpy encodec

Community dependencies used here:
    - hubert.pre_kmeans_hubert.CustomHubert
    - hubert.customtokenizer.CustomTokenizer

Examples
--------
Clone a voice:
    python advanced_bark_cloner.py clone ref.wav --name neon_assassin \
      --hubert-ckpt ./hubert.pt --tokenizer-ckpt ./tokenizer.pth

Speak text:
    python advanced_bark_cloner.py speak \
      --voice neon_assassin \
      --text "Systems online. Target acquired. Engaging." \
      --threads 6 --trim --target-peak 0.95 --write-json

Batch from a text file:
    python advanced_bark_cloner.py batch \
      --voice neon_assassin \
      --input script.txt \
      --threads 6 --trim --write-json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import sounddevice as sd
import torch
import torchaudio
from scipy.io.wavfile import write as write_wav

from bark import SAMPLE_RATE, generate_audio
from bark.generation import load_codec_model
from encodec.utils import convert_audio

try:
    from hubert.pre_kmeans_hubert import CustomHubert
    from hubert.customtokenizer import CustomTokenizer
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Missing HuBERT/tokenizer modules. Install a Bark voice-cloning compatible repo first.\n"
        f"Import error: {exc}"
    )

# Speed/memory toggles. Override from shell if desired.
os.environ.setdefault("SUNO_OFFLOAD_CPU", "True")
os.environ.setdefault("SUNO_USE_SMALL_MODELS", "True")

VOICE_DIR = Path.home() / ".bark" / "prompts"
OUTPUT_DIR = Path.cwd() / "outputs"
VOICE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class RenderConfig:
    voice: str
    threads: int = 4
    silence_secs: float = 0.18
    max_retries: int = 2
    target_peak: float = 0.95
    trim: bool = False
    play: bool = False
    write_json: bool = False
    sentence_pause_scale: float = 1.0


@dataclass
class SegmentMeta:
    index: int
    text: str
    samples: int
    seconds: float
    retries: int


@dataclass
class RenderMeta:
    id: str
    voice: str
    output_wav: str
    sample_rate: int
    duration_seconds: float
    config: dict
    segments: List[SegmentMeta]


def device_string() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text)
    cleaned = [p.strip() for p in parts if p.strip()]
    return cleaned or [text]


def normalize_peak(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= 0:
        return audio.astype(np.float32, copy=False)
    scale = min(target_peak / peak, 1.5)
    return (audio * scale).astype(np.float32, copy=False)


def trim_silence(audio: np.ndarray, threshold: float = 0.005) -> np.ndarray:
    if audio.size == 0:
        return audio
    idx = np.where(np.abs(audio) > threshold)[0]
    if idx.size == 0:
        return audio
    start, end = int(idx[0]), int(idx[-1]) + 1
    return audio[start:end]


def sentence_pause(sentence: str, base_secs: float, scale: float) -> np.ndarray:
    extra = 0.0
    if sentence.endswith(("?", "!")):
        extra = 0.06
    elif sentence.endswith(":"):
        extra = 0.04
    secs = max(0.0, (base_secs + extra) * scale)
    return np.zeros(int(secs * SAMPLE_RATE), dtype=np.float32)


def load_voice_prompt_path(voice: str) -> str:
    path = VOICE_DIR / f"{voice}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Voice prompt not found: {path}\n"
            "Run the clone command first, or copy a Bark history prompt into ~/.bark/prompts/."
        )
    return voice


def _generate_one(sentence: str, voice: str, trim: bool, target_peak: float, max_retries: int) -> Tuple[np.ndarray, int]:
    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            audio = generate_audio(sentence, history_prompt=voice)
            audio = np.asarray(audio, dtype=np.float32)
            if trim:
                audio = trim_silence(audio)
            audio = normalize_peak(audio, target_peak=target_peak)
            return audio, attempt
        except Exception as exc:  # pragma: no cover
            last_error = exc
            time.sleep(0.2 * (attempt + 1))
    assert last_error is not None
    raise RuntimeError(f"Failed to generate sentence after retries: {last_error}")


def render_text(text: str, config: RenderConfig) -> Tuple[np.ndarray, List[SegmentMeta]]:
    voice = load_voice_prompt_path(config.voice)
    sentences = split_sentences(text)
    if not sentences:
        raise ValueError("No text to render.")

    rendered: List[Optional[np.ndarray]] = [None] * len(sentences)
    meta: List[Optional[SegmentMeta]] = [None] * len(sentences)

    with ThreadPoolExecutor(max_workers=max(1, config.threads)) as pool:
        future_map = {
            pool.submit(
                _generate_one,
                sentence,
                voice,
                config.trim,
                config.target_peak,
                config.max_retries,
            ): idx
            for idx, sentence in enumerate(sentences)
        }

        for future in as_completed(future_map):
            idx = future_map[future]
            sentence = sentences[idx]
            audio, retries = future.result()
            rendered[idx] = audio
            meta[idx] = SegmentMeta(
                index=idx,
                text=sentence,
                samples=int(audio.shape[0]),
                seconds=float(audio.shape[0] / SAMPLE_RATE),
                retries=int(retries),
            )

    pieces: List[np.ndarray] = []
    for idx, sentence in enumerate(sentences):
        chunk = rendered[idx]
        assert chunk is not None
        pieces.append(chunk)
        if idx < len(sentences) - 1:
            pieces.append(sentence_pause(sentence, config.silence_secs, config.sentence_pause_scale))

    full = np.concatenate(pieces).astype(np.float32, copy=False)
    return full, [m for m in meta if m is not None]


def save_render(audio: np.ndarray, config: RenderConfig, segments: List[SegmentMeta]) -> Tuple[Path, Optional[Path]]:
    run_id = uuid.uuid4().hex[:12]
    wav_path = OUTPUT_DIR / f"{config.voice}_{run_id}.wav"
    write_wav(str(wav_path), SAMPLE_RATE, audio)

    json_path: Optional[Path] = None
    if config.write_json:
        payload = RenderMeta(
            id=run_id,
            voice=config.voice,
            output_wav=str(wav_path),
            sample_rate=SAMPLE_RATE,
            duration_seconds=float(audio.shape[0] / SAMPLE_RATE),
            config=asdict(config),
            segments=segments,
        )
        json_path = OUTPUT_DIR / f"{config.voice}_{run_id}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    **asdict(payload),
                    "segments": [asdict(seg) for seg in segments],
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
    return wav_path, json_path


def play_audio(audio: np.ndarray) -> None:
    sd.play(audio, samplerate=SAMPLE_RATE)
    sd.wait()


def clone_voice(reference_wav: str, voice_name: str, hubert_ckpt: str, tokenizer_ckpt: str) -> Path:
    reference = Path(reference_wav)
    if not reference.exists():
        raise FileNotFoundError(f"Reference WAV not found: {reference}")

    codec = load_codec_model(use_gpu=torch.cuda.is_available())
    wav, sr = torchaudio.load(str(reference))
    wav = convert_audio(wav, sr, codec.sample_rate, codec.channels).to(codec.device)

    hubert = CustomHubert(checkpoint_path=hubert_ckpt).to(codec.device)
    tokenizer = CustomTokenizer.load_from_checkpoint(tokenizer_ckpt).to(codec.device)

    with torch.no_grad():
        semantic_vectors = hubert.forward(wav, input_sample_hz=codec.sample_rate)
        semantic_tokens = tokenizer.get_token(semantic_vectors).cpu().numpy()
        encoded_frames = codec.encode(wav.unsqueeze(0))

    codes = torch.cat([enc[0] for enc in encoded_frames], dim=-1).squeeze().cpu().numpy()

    out_path = VOICE_DIR / f"{voice_name}.npz"
    np.savez(
        out_path,
        fine_prompt=codes,
        coarse_prompt=codes[:2, :],
        semantic_prompt=semantic_tokens,
    )
    return out_path


def batch_texts_from_file(path: str) -> List[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    text = p.read_text(encoding="utf-8")
    blocks = [b.strip() for b in re.split(r"\n\s*\n+", text) if b.strip()]
    return blocks or [text.strip()]


def cmd_clone(args: argparse.Namespace) -> int:
    out = clone_voice(args.reference, args.name, args.hubert_ckpt, args.tokenizer_ckpt)
    print(f"Cloned voice saved to: {out}")
    return 0


def cmd_speak(args: argparse.Namespace) -> int:
    config = RenderConfig(
        voice=args.voice,
        threads=args.threads,
        silence_secs=args.silence_secs,
        max_retries=args.max_retries,
        target_peak=args.target_peak,
        trim=args.trim,
        play=not args.no_play,
        write_json=args.write_json,
        sentence_pause_scale=args.pause_scale,
    )
    audio, segments = render_text(args.text, config)
    wav_path, json_path = save_render(audio, config, segments)
    print(f"Saved WAV: {wav_path}")
    if json_path:
        print(f"Saved JSON: {json_path}")
    if config.play:
        play_audio(audio)
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    blocks = batch_texts_from_file(args.input)
    produced = []
    for idx, block in enumerate(blocks, start=1):
        config = RenderConfig(
            voice=args.voice,
            threads=args.threads,
            silence_secs=args.silence_secs,
            max_retries=args.max_retries,
            target_peak=args.target_peak,
            trim=args.trim,
            play=False,
            write_json=args.write_json,
            sentence_pause_scale=args.pause_scale,
        )
        audio, segments = render_text(block, config)
        wav_path, json_path = save_render(audio, config, segments)
        produced.append((idx, wav_path, json_path))

    for idx, wav_path, json_path in produced:
        print(f"[{idx}] WAV: {wav_path}")
        if json_path:
            print(f"[{idx}] JSON: {json_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Advanced Bark voice cloner and renderer")
    sub = parser.add_subparsers(dest="command", required=True)

    clone = sub.add_parser("clone", help="Create a Bark history prompt from a reference WAV")
    clone.add_argument("reference", help="Reference WAV path")
    clone.add_argument("--name", default="badass_voice", help="Name for the cloned voice prompt")
    clone.add_argument("--hubert-ckpt", required=True, help="Path to HuBERT checkpoint")
    clone.add_argument("--tokenizer-ckpt", required=True, help="Path to tokenizer checkpoint")
    clone.set_defaults(func=cmd_clone)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--voice", required=True, help="Name of cloned voice prompt")
    common.add_argument("--threads", type=int, default=4, help="Parallel sentence workers")
    common.add_argument("--silence-secs", type=float, default=0.18, help="Base pause between sentences")
    common.add_argument("--max-retries", type=int, default=2, help="Retries per sentence")
    common.add_argument("--target-peak", type=float, default=0.95, help="Peak normalization target")
    common.add_argument("--pause-scale", type=float, default=1.0, help="Global sentence pause multiplier")
    common.add_argument("--trim", action="store_true", help="Trim low-level leading/trailing silence")
    common.add_argument("--write-json", action="store_true", help="Write render metadata JSON")

    speak = sub.add_parser("speak", parents=[common], help="Render one text string")
    speak.add_argument("--text", required=True, help="Text to render")
    speak.add_argument("--no-play", action="store_true", help="Skip playback")
    speak.set_defaults(func=cmd_speak)

    batch = sub.add_parser("batch", parents=[common], help="Render paragraphs from a text file")
    batch.add_argument("--input", required=True, help="UTF-8 text file; blank lines split blocks")
    batch.set_defaults(func=cmd_batch)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
