# Advanced Bark Voice Cloner

This package gives you a more capable Bark-based cloning workflow than the original sentence-only snippet.

## Files
- `advanced_bark_cloner.py` - main script
- `architecture.thought.md` - design notes
- `implementation.thought.md` - implementation notes and extension ideas

## What it adds
- Bark-compatible voice prompt generation from a reference WAV
- derived voice variants for making a close-but-not-identical new voice
- long-form sentence chunking
- multithreaded generation
- retries for flaky generations
- optional silence trimming
- peak normalization
- batch rendering from a text file
- expressive prompt planning with emotion presets
- inline nonverbal cues like laughs, sighs, breaths, gasps, and whispers
- optional JSON sidecar metadata for each render
- separate voice library and outputs folder

## Install
```bash
pip install bark sounddevice torchaudio scipy numpy encodec
```

You also need a Bark voice-cloning compatible HuBERT + tokenizer setup available in Python:
- `hubert.pre_kmeans_hubert.CustomHubert`
- `hubert.customtokenizer.CustomTokenizer`

## Clone a voice
```bash
python advanced_bark_cloner.py clone reference.wav \
  --name neon_assassin \
  --hubert-ckpt ./hubert.pt \
  --tokenizer-ckpt ./tokenizer.pth
```

This writes a Bark prompt to:
```text
~/.bark/prompts/neon_assassin.npz
```

## Derive a close voice variant
This is the new path for making a slightly different voice from an existing clone without starting over from raw audio.

```bash
python advanced_bark_cloner.py derive neon_assassin \
  --name neon_assassin_smokier \
  --strength 0.18 \
  --semantic-jitter 0.05 \
  --seed 7
```

Smaller `--strength` values stay closer to the original clone. Larger values push the prompt farther away.

## Speak expressive text
```bash
python advanced_bark_cloner.py speak \
  --voice neon_assassin \
  --emotion dramatic \
  --emotion-intensity 0.7 \
  --humanize 0.35 \
  --text "[breath] Systems online. [laugh] I told you we'd make it." \
  --threads 6 \
  --trim \
  --write-json
```

You can also temporarily render with a slightly different derived voice without saving it permanently:

```bash
python advanced_bark_cloner.py speak \
  --voice neon_assassin \
  --variant-strength 0.14 \
  --semantic-jitter 0.04 \
  --text "This uses a temporary close voice variant."
```

## Inline expressive controls
The renderer understands lightweight directives embedded directly in the text.

```text
[laugh] [sigh] [breath] [gasp] [sob] [whisper]
[emotion:angry] [emotion:sad] [emotion:excited] [emotion:whisper]
[intensity:0.8] [pause:1.4] [reset]
```

Example:

```text
[emotion:nervous] [breath] We should not be here.
[pause:1.6] Did you hear that?
[emotion:excited] [laugh] Wait, I think it worked!
```

These are Bark prompt-shaping heuristics. They are not guaranteed controls, but they do make it much easier to push the model toward emotional and nonverbal delivery.

## Batch mode
Create a UTF-8 text file with blocks separated by blank lines:

```text
[emotion:calm] Intro line here.

[emotion:sad] Second paragraph here.

[emotion:excited] [laugh] Third paragraph here.
```

Then run:

```bash
python advanced_bark_cloner.py batch \
  --voice neon_assassin \
  --input script.txt \
  --emotion calm \
  --humanize 0.2 \
  --trim \
  --write-json
```

## Output
Generated WAVs and optional JSON metadata land in:
```text
./outputs/
```

The JSON now includes per-segment prompt text, cues, emotion, pause scaling, and target peak so you can inspect how the expressive planner shaped each line.

## Reality check
This is a practical Bark cloning pipeline, not a guaranteed one-click turnkey official Bark feature. It depends on the HuBERT/tokenizer pieces from the Bark cloning ecosystem. Your checkpoint compatibility matters, and expressive cues are still best-effort prompt engineering rather than true fine-grained prosody control.
