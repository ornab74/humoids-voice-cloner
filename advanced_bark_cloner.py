#!/usr/bin/env python3
"""
Advanced Bark Voice Cloner + Expressive Long-Form Renderer

This script now covers three related workflows:
1) clone: build a Bark-compatible history prompt (.npz) from a reference WAV
2) derive: create a slightly different variant voice from an existing clone
3) speak/batch: render expressive text with emotion tags, cues, retries, metadata,
   silence control, optional prompt variation, and optional playback

Examples
--------
Clone a voice:
    python advanced_bark_cloner.py clone ref.wav --name neon_assassin \
      --hubert-ckpt ./hubert.pt --tokenizer-ckpt ./tokenizer.pth

Derive a close variant:
    python advanced_bark_cloner.py derive neon_assassin \
      --name neon_assassin_smokier --strength 0.18 --semantic-jitter 0.05

Speak expressive text:
    python advanced_bark_cloner.py speak \
      --voice neon_assassin \
      --emotion dramatic \
      --humanize 0.35 \
      --text "[breath] Systems online. [laugh] I told you we'd make it." \
      --threads 6 --trim --write-json

Inline control tags
-------------------
You can place lightweight directives in the text:
    [laugh] [sigh] [breath] [gasp] [sob] [whisper]
    [emotion:angry] [emotion:sad] [emotion:excited] [emotion:whisper]
    [intensity:0.8] [pause:1.4] [reset]

These are Bark prompt-shaping heuristics rather than guaranteed phoneme-level control,
but they make it much easier to push the model toward emotion and nonverbal delivery.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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

DIRECTIVE_PATTERN = re.compile(r"\[([^\[\]]+)\]")


@dataclass(frozen=True)
class CueStyle:
    low: str
    mid: str
    high: str
    pause_scale: float = 1.0


@dataclass(frozen=True)
class EmotionStyle:
    low: str
    mid: str
    high: str
    pause_scale: float = 1.0
    peak_scale: float = 1.0
    auto_cues: Tuple[str, ...] = ()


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
    emotion: str = "neutral"
    emotion_intensity: float = 0.45
    humanize: float = 0.0
    seed: Optional[int] = None
    variant_strength: float = 0.0
    semantic_jitter: float = 0.03
    history_prompt: Optional[str] = None


@dataclass
class PlannerState:
    emotion: str
    intensity: float
    next_pause_scale: Optional[float] = None


@dataclass
class PlannedSegment:
    index: int
    text: str
    prompt_text: str
    emotion: str
    emotion_intensity: float
    cues: List[str]
    pause_scale: float
    target_peak: float
    voice_prompt: str


@dataclass
class SegmentMeta:
    index: int
    text: str
    prompt_text: str
    voice_prompt: str
    emotion: str
    emotion_intensity: float
    cues: List[str]
    pause_scale: float
    target_peak: float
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


CUE_ALIASES = {
    "laughs": "laugh",
    "laughing": "laugh",
    "giggle": "laugh",
    "giggles": "laugh",
    "chuckles": "chuckle",
    "sighs": "sigh",
    "breathe": "breath",
    "breathes": "breath",
    "gasping": "gasp",
    "cries": "sob",
    "cry": "sob",
    "whispers": "whisper",
    "whispering": "whisper",
}

EMOTION_ALIASES = {
    "happy": "cheerful",
    "joyful": "cheerful",
    "mad": "angry",
    "furious": "angry",
    "anxious": "nervous",
    "soft": "calm",
    "quiet": "whisper",
}

CUE_STYLES: Dict[str, CueStyle] = {
    "laugh": CueStyle("[soft laugh]", "[laughs softly]", "[bursts into laughter]", pause_scale=0.95),
    "chuckle": CueStyle("[small chuckle]", "[chuckles]", "[warm, amused chuckle]", pause_scale=0.95),
    "sigh": CueStyle("[soft sigh]", "[sighs]", "[heavy sigh]", pause_scale=1.25),
    "breath": CueStyle("[breathes in]", "[takes a breath]", "[draws a shaky breath]", pause_scale=1.12),
    "gasp": CueStyle("[tiny gasp]", "[gasps]", "[sharp gasp]", pause_scale=1.16),
    "sob": CueStyle("[voice wavers]", "[voice breaks]", "[fights back tears]", pause_scale=1.34),
    "whisper": CueStyle("[under the breath]", "[drops to a whisper]", "[urgent whisper]", pause_scale=1.08),
    "snicker": CueStyle("[snickers softly]", "[snickers]", "[can barely contain a snicker]", pause_scale=0.95),
}

EMOTION_STYLES: Dict[str, EmotionStyle] = {
    "neutral": EmotionStyle("", "", "", pause_scale=1.0, peak_scale=1.0, auto_cues=("breath",)),
    "calm": EmotionStyle(
        "[gentle, steady tone]",
        "[speaks calmly]",
        "[deeply calm, reassuring tone]",
        pause_scale=1.15,
        peak_scale=0.95,
        auto_cues=("breath", "sigh"),
    ),
    "cheerful": EmotionStyle(
        "[light smile in the voice]",
        "[speaks cheerfully]",
        "[bright, delighted energy]",
        pause_scale=0.95,
        peak_scale=1.0,
        auto_cues=("laugh", "chuckle"),
    ),
    "excited": EmotionStyle(
        "[eager voice]",
        "[speaks excitedly]",
        "[bursting with excitement]",
        pause_scale=0.88,
        peak_scale=1.02,
        auto_cues=("laugh", "breath", "gasp"),
    ),
    "sad": EmotionStyle(
        "[soft sadness in the voice]",
        "[speaks sadly]",
        "[heavy sadness in the voice]",
        pause_scale=1.25,
        peak_scale=0.92,
        auto_cues=("sigh", "breath", "sob"),
    ),
    "angry": EmotionStyle(
        "[tense voice]",
        "[speaks angrily]",
        "[sharp, furious delivery]",
        pause_scale=0.9,
        peak_scale=1.0,
        auto_cues=("breath", "gasp"),
    ),
    "dramatic": EmotionStyle(
        "[dramatic tension]",
        "[cinematic dramatic delivery]",
        "[large, theatrical emotion]",
        pause_scale=1.05,
        peak_scale=1.0,
        auto_cues=("breath", "sigh", "laugh"),
    ),
    "nervous": EmotionStyle(
        "[slightly nervous tone]",
        "[nervous voice]",
        "[shaky, anxious delivery]",
        pause_scale=1.12,
        peak_scale=0.97,
        auto_cues=("breath", "gasp", "sigh"),
    ),
    "whisper": EmotionStyle(
        "[near whisper]",
        "[whispering]",
        "[urgent whisper]",
        pause_scale=1.08,
        peak_scale=0.78,
        auto_cues=("breath", "sigh"),
    ),
}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def pick_level(low: str, mid: str, high: str, intensity: float) -> str:
    intensity = clamp(float(intensity), 0.0, 1.0)
    if intensity < 0.34:
        return low
    if intensity < 0.68:
        return mid
    return high


def clean_spacing(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([\[(])\s+", r"\1", text)
    text = re.sub(r"\s+([\]\)])", r"\1", text)
    return text.strip()


def normalize_emotion_name(emotion: str) -> str:
    key = emotion.strip().lower()
    key = EMOTION_ALIASES.get(key, key)
    return key if key in EMOTION_STYLES else "neutral"


def resolve_cue_name(name: str) -> Optional[str]:
    key = name.strip().lower()
    key = CUE_ALIASES.get(key, key)
    return key if key in CUE_STYLES else None


def emotion_choices() -> List[str]:
    return sorted(EMOTION_STYLES.keys())


def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\[])", text)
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


def load_voice_prompt_arrays(voice: str) -> Dict[str, np.ndarray]:
    load_voice_prompt_path(voice)
    path = VOICE_DIR / f"{voice}.npz"
    with np.load(path, allow_pickle=False) as prompt:
        return {key: np.asarray(prompt[key]).copy() for key in prompt.files}


def crop_prompt_window(prompt: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    if prompt.ndim == 0 or strength <= 0:
        return prompt.copy()

    total = prompt.shape[-1]
    if total < 32:
        return prompt.copy()

    keep_ratio = 1.0 - clamp(strength, 0.0, 0.45)
    keep = max(min(total, 24), int(round(total * keep_ratio)))
    keep = min(total, keep)
    if keep >= total:
        return prompt.copy()

    start = int(rng.integers(0, total - keep + 1))
    end = start + keep
    return prompt[..., start:end].copy()


def jitter_semantic_prompt(prompt: np.ndarray, amount: float, rng: np.random.Generator) -> np.ndarray:
    amount = clamp(amount, 0.0, 0.35)
    if prompt.ndim == 0 or amount <= 0:
        return prompt.copy()

    mutated = prompt.copy()
    total = mutated.shape[-1]
    if total < 8:
        return mutated

    swaps = max(1, int(round(total * amount)))
    for _ in range(swaps):
        i = int(rng.integers(0, total))
        radius = int(rng.integers(1, min(6, total)))
        j = int(np.clip(i + int(rng.integers(-radius, radius + 1)), 0, total - 1))
        left = np.array(mutated[..., i], copy=True)
        mutated[..., i] = mutated[..., j]
        mutated[..., j] = left

    if total >= 16 and amount >= 0.08:
        max_roll = max(1, int(total * min(amount, 0.12)))
        shift = int(rng.integers(-max_roll, max_roll + 1))
        mutated = np.roll(mutated, shift=shift, axis=-1)

    return mutated


def derive_voice_prompt(
    source_voice: str,
    new_name: str,
    strength: float = 0.18,
    semantic_jitter: float = 0.04,
    seed: Optional[int] = None,
) -> Path:
    prompt = load_voice_prompt_arrays(source_voice)
    rng = np.random.default_rng(seed)

    derived: Dict[str, np.ndarray] = {}
    for key, value in prompt.items():
        if key in {"fine_prompt", "coarse_prompt", "semantic_prompt"}:
            shifted = crop_prompt_window(value, strength, rng)
            if key == "semantic_prompt":
                shifted = jitter_semantic_prompt(shifted, semantic_jitter + strength * 0.25, rng)
            derived[key] = shifted
        else:
            derived[key] = value.copy()

    out_path = VOICE_DIR / f"{new_name}.npz"
    np.savez(out_path, **derived)
    return out_path


def render_cue_text(cue_name: str, intensity: float) -> str:
    cue = CUE_STYLES[cue_name]
    return pick_level(cue.low, cue.mid, cue.high, intensity)


def render_emotion_text(emotion: str, intensity: float) -> str:
    style = EMOTION_STYLES[emotion]
    return pick_level(style.low, style.mid, style.high, intensity)


def parse_inline_directives(
    sentence: str,
    state: PlannerState,
    config: RenderConfig,
) -> Tuple[str, List[str], PlannerState]:
    emitted: List[str] = []
    cues: List[str] = []
    cursor = 0
    local = PlannerState(
        emotion=state.emotion,
        intensity=state.intensity,
        next_pause_scale=state.next_pause_scale,
    )

    for match in DIRECTIVE_PATTERN.finditer(sentence):
        literal = sentence[cursor : match.start()]
        if literal:
            emitted.append(literal)

        token = match.group(1).strip()
        lowered = token.lower().replace("=", ":")

        cue_name = resolve_cue_name(lowered)
        if cue_name:
            emitted.append(render_cue_text(cue_name, local.intensity))
            cues.append(cue_name)
            cursor = match.end()
            continue

        if lowered == "reset":
            local.emotion = normalize_emotion_name(config.emotion)
            local.intensity = clamp(config.emotion_intensity, 0.0, 1.0)
            local.next_pause_scale = None
            cursor = match.end()
            continue

        if lowered in EMOTION_STYLES:
            local.emotion = lowered
            cursor = match.end()
            continue

        for prefix in ("emotion:", "style:", "mood:"):
            if lowered.startswith(prefix):
                local.emotion = normalize_emotion_name(lowered.split(":", 1)[1])
                break
        else:
            if lowered.startswith("intensity:"):
                value = lowered.split(":", 1)[1]
                local.intensity = clamp(float(value), 0.0, 1.0)
                cursor = match.end()
                continue
            if lowered.startswith("pause:"):
                value = lowered.split(":", 1)[1]
                local.next_pause_scale = clamp(float(value), 0.2, 3.0)
                cursor = match.end()
                continue
            emitted.append(f"[{token}]")
            cursor = match.end()
            continue

        cursor = match.end()

    tail = sentence[cursor:]
    if tail:
        emitted.append(tail)

    spoken = clean_spacing(" ".join(part for part in emitted if part.strip()))
    return spoken, cues, local


def humanize_text(text: str, humanize: float, emotion: str, rng: np.random.Generator) -> str:
    humanize = clamp(humanize, 0.0, 1.0)
    if humanize <= 0 or len(text.split()) < 6:
        return text

    shaped = text
    if "," in shaped and rng.random() < humanize * 0.85:
        shaped = shaped.replace(",", ", ...", 1)
    elif len(shaped.split()) > 12 and rng.random() < humanize * 0.4:
        words = shaped.split()
        pivot = len(words) // 2
        words.insert(pivot, "...")
        shaped = " ".join(words)

    if emotion in {"excited", "angry", "cheerful", "dramatic"} and shaped.endswith(".") and rng.random() < humanize * 0.7:
        shaped = f"{shaped[:-1]}!"
    if emotion in {"sad", "whisper", "nervous"} and shaped.endswith("!") and rng.random() < humanize * 0.6:
        shaped = f"{shaped[:-1]}..."

    return clean_spacing(shaped)


def maybe_add_auto_cue(
    text: str,
    emotion: str,
    intensity: float,
    humanize: float,
    existing_cues: List[str],
    rng: np.random.Generator,
) -> Tuple[str, List[str]]:
    if humanize <= 0 or existing_cues or len(text.split()) < 4:
        return text, []

    style = EMOTION_STYLES[emotion]
    if not style.auto_cues:
        return text, []

    chance = humanize * (0.35 + intensity * 0.4)
    if len(text.split()) > 14:
        chance += 0.08
    if rng.random() >= min(chance, 0.75):
        return text, []

    cue_name = str(rng.choice(style.auto_cues))
    cue_text = render_cue_text(cue_name, intensity)
    return clean_spacing(f"{cue_text} {text}"), [cue_name]


def plan_segments(text: str, config: RenderConfig) -> List[PlannedSegment]:
    sentences = split_sentences(text)
    if not sentences:
        return []

    rng = np.random.default_rng(config.seed)
    state = PlannerState(
        emotion=normalize_emotion_name(config.emotion),
        intensity=clamp(config.emotion_intensity, 0.0, 1.0),
    )

    voice_prompt = config.history_prompt or config.voice
    planned: List[PlannedSegment] = []

    for raw_sentence in sentences:
        spoken, cues, state = parse_inline_directives(raw_sentence, state, config)
        if not spoken:
            continue

        spoken, auto_cues = maybe_add_auto_cue(
            spoken,
            state.emotion,
            state.intensity,
            clamp(config.humanize, 0.0, 1.0),
            cues,
            rng,
        )
        cues = cues + auto_cues
        spoken = humanize_text(spoken, config.humanize, state.emotion, rng)

        emotion_prefix = render_emotion_text(state.emotion, state.intensity)
        prompt_text = clean_spacing(f"{emotion_prefix} {spoken}" if emotion_prefix else spoken)

        pause_scale = EMOTION_STYLES[state.emotion].pause_scale
        if state.next_pause_scale is not None:
            pause_scale *= state.next_pause_scale
            state.next_pause_scale = None
        if cues:
            pause_scale *= max(CUE_STYLES.get(cue, CueStyle("", "", "")).pause_scale for cue in cues)
        pause_scale *= config.sentence_pause_scale

        segment_target_peak = clamp(
            config.target_peak * EMOTION_STYLES[state.emotion].peak_scale,
            0.1,
            1.0,
        )

        planned.append(
            PlannedSegment(
                index=len(planned),
                text=clean_spacing(raw_sentence),
                prompt_text=prompt_text,
                emotion=state.emotion,
                emotion_intensity=state.intensity,
                cues=cues,
                pause_scale=clamp(pause_scale, 0.2, 3.0),
                target_peak=segment_target_peak,
                voice_prompt=voice_prompt,
            )
        )

    return planned


def _generate_one(
    sentence: str,
    voice_prompt: str,
    trim: bool,
    target_peak: float,
    max_retries: int,
) -> Tuple[np.ndarray, int]:
    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            audio = generate_audio(sentence, history_prompt=voice_prompt)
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
    history_prompt = load_voice_prompt_path(config.history_prompt or config.voice)
    planned = plan_segments(text, config)
    if not planned:
        raise ValueError("No text to render.")

    rendered: List[Optional[np.ndarray]] = [None] * len(planned)
    meta: List[Optional[SegmentMeta]] = [None] * len(planned)

    with ThreadPoolExecutor(max_workers=max(1, config.threads)) as pool:
        future_map = {
            pool.submit(
                _generate_one,
                segment.prompt_text,
                history_prompt,
                config.trim,
                segment.target_peak,
                config.max_retries,
            ): idx
            for idx, segment in enumerate(planned)
        }

        for future in as_completed(future_map):
            idx = future_map[future]
            segment = planned[idx]
            audio, retries = future.result()
            rendered[idx] = audio
            meta[idx] = SegmentMeta(
                index=idx,
                text=segment.text,
                prompt_text=segment.prompt_text,
                voice_prompt=history_prompt,
                emotion=segment.emotion,
                emotion_intensity=segment.emotion_intensity,
                cues=segment.cues,
                pause_scale=segment.pause_scale,
                target_peak=segment.target_peak,
                samples=int(audio.shape[0]),
                seconds=float(audio.shape[0] / SAMPLE_RATE),
                retries=int(retries),
            )

    pieces: List[np.ndarray] = []
    for idx, segment in enumerate(planned):
        chunk = rendered[idx]
        assert chunk is not None
        pieces.append(chunk)
        if idx < len(planned) - 1:
            pieces.append(sentence_pause(segment.prompt_text, config.silence_secs, segment.pause_scale))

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


def build_render_config(args: argparse.Namespace, play: bool) -> RenderConfig:
    return RenderConfig(
        voice=args.voice,
        threads=args.threads,
        silence_secs=args.silence_secs,
        max_retries=args.max_retries,
        target_peak=args.target_peak,
        trim=args.trim,
        play=play,
        write_json=args.write_json,
        sentence_pause_scale=args.pause_scale,
        emotion=args.emotion,
        emotion_intensity=args.emotion_intensity,
        humanize=args.humanize,
        seed=args.seed,
        variant_strength=args.variant_strength,
        semantic_jitter=args.semantic_jitter,
    )


def prepare_history_prompt(config: RenderConfig) -> Tuple[RenderConfig, List[Path]]:
    cleanup_paths: List[Path] = []
    if config.variant_strength <= 0:
        config.history_prompt = config.voice
        return config, cleanup_paths

    temp_name = f"__render_variant_{config.voice}_{uuid.uuid4().hex[:10]}"
    path = derive_voice_prompt(
        source_voice=config.voice,
        new_name=temp_name,
        strength=config.variant_strength,
        semantic_jitter=config.semantic_jitter,
        seed=config.seed,
    )
    config.history_prompt = temp_name
    cleanup_paths.append(path)
    return config, cleanup_paths


def cleanup_prompt_files(paths: Sequence[Path]) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass


def cmd_clone(args: argparse.Namespace) -> int:
    out = clone_voice(args.reference, args.name, args.hubert_ckpt, args.tokenizer_ckpt)
    print(f"Cloned voice saved to: {out}")
    return 0


def cmd_derive(args: argparse.Namespace) -> int:
    out = derive_voice_prompt(
        source_voice=args.source,
        new_name=args.name,
        strength=args.strength,
        semantic_jitter=args.semantic_jitter,
        seed=args.seed,
    )
    print(f"Derived voice saved to: {out}")
    return 0


def cmd_speak(args: argparse.Namespace) -> int:
    config = build_render_config(args, play=not args.no_play)
    config, cleanup_paths = prepare_history_prompt(config)
    try:
        audio, segments = render_text(args.text, config)
        wav_path, json_path = save_render(audio, config, segments)
        if config.history_prompt and config.history_prompt != config.voice:
            print(f"Using derived render voice: {config.history_prompt}")
        print(f"Saved WAV: {wav_path}")
        if json_path:
            print(f"Saved JSON: {json_path}")
        if config.play:
            play_audio(audio)
        return 0
    finally:
        cleanup_prompt_files(cleanup_paths)


def cmd_batch(args: argparse.Namespace) -> int:
    blocks = batch_texts_from_file(args.input)
    config_template = build_render_config(args, play=False)
    config_template, cleanup_paths = prepare_history_prompt(config_template)
    produced = []

    try:
        for idx, block in enumerate(blocks, start=1):
            config = RenderConfig(**asdict(config_template))
            audio, segments = render_text(block, config)
            wav_path, json_path = save_render(audio, config, segments)
            produced.append((idx, wav_path, json_path))

        if config_template.history_prompt and config_template.history_prompt != config_template.voice:
            print(f"Using derived render voice: {config_template.history_prompt}")
        for idx, wav_path, json_path in produced:
            print(f"[{idx}] WAV: {wav_path}")
            if json_path:
                print(f"[{idx}] JSON: {json_path}")
        return 0
    finally:
        cleanup_prompt_files(cleanup_paths)


def add_common_render_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--voice", required=True, help="Name of cloned voice prompt")
    parser.add_argument("--threads", type=int, default=4, help="Parallel sentence workers")
    parser.add_argument("--silence-secs", type=float, default=0.18, help="Base pause between segments")
    parser.add_argument("--max-retries", type=int, default=2, help="Retries per segment")
    parser.add_argument("--target-peak", type=float, default=0.95, help="Peak normalization target")
    parser.add_argument("--pause-scale", type=float, default=1.0, help="Global segment pause multiplier")
    parser.add_argument("--trim", action="store_true", help="Trim low-level leading/trailing silence")
    parser.add_argument("--write-json", action="store_true", help="Write render metadata JSON")
    parser.add_argument(
        "--emotion",
        default="neutral",
        choices=emotion_choices(),
        help="Default emotion prompt applied until changed with inline tags",
    )
    parser.add_argument(
        "--emotion-intensity",
        type=float,
        default=0.45,
        help="Default emotion intensity from 0.0 to 1.0",
    )
    parser.add_argument(
        "--humanize",
        type=float,
        default=0.0,
        help="Add small hesitations and auto-cues from 0.0 to 1.0",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed for repeatable expressive planning")
    parser.add_argument(
        "--variant-strength",
        type=float,
        default=0.0,
        help="Temporarily derive a close voice variant for this render, 0.0 to 0.45",
    )
    parser.add_argument(
        "--semantic-jitter",
        type=float,
        default=0.03,
        help="How much semantic movement to use when deriving a variant voice",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Advanced Bark voice cloner and expressive renderer")
    sub = parser.add_subparsers(dest="command", required=True)

    clone = sub.add_parser("clone", help="Create a Bark history prompt from a reference WAV")
    clone.add_argument("reference", help="Reference WAV path")
    clone.add_argument("--name", default="badass_voice", help="Name for the cloned voice prompt")
    clone.add_argument("--hubert-ckpt", required=True, help="Path to HuBERT checkpoint")
    clone.add_argument("--tokenizer-ckpt", required=True, help="Path to tokenizer checkpoint")
    clone.set_defaults(func=cmd_clone)

    derive = sub.add_parser("derive", help="Create a slightly different voice from an existing clone")
    derive.add_argument("source", help="Existing cloned voice prompt name")
    derive.add_argument("--name", required=True, help="Name for the derived voice prompt")
    derive.add_argument("--strength", type=float, default=0.18, help="How different the derived prompt should be")
    derive.add_argument(
        "--semantic-jitter",
        type=float,
        default=0.04,
        help="How much semantic reshaping to apply inside the derived prompt",
    )
    derive.add_argument("--seed", type=int, default=None, help="Seed for deterministic derived prompts")
    derive.set_defaults(func=cmd_derive)

    speak = sub.add_parser("speak", help="Render one expressive text string")
    add_common_render_args(speak)
    speak.add_argument("--text", required=True, help="Text to render")
    speak.add_argument("--no-play", action="store_true", help="Skip playback")
    speak.set_defaults(func=cmd_speak)

    batch = sub.add_parser("batch", help="Render paragraphs from a text file")
    add_common_render_args(batch)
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
