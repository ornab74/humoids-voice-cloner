# Advanced Bark Voice Cloner

This package gives you a more serious Bark-based cloning workflow than the original sentence-only snippet.

## Files
- `advanced_bark_cloner.py` — main script
- `architecture.thought.md` — design notes
- `implementation.thought.md` — implementation notes and extension ideas

## What it adds
- Bark-compatible voice prompt generation from a reference WAV
- long-form sentence chunking
- multithreaded generation
- retries for flaky generations
- optional silence trimming
- peak normalization
- batch rendering from a text file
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

## Speak text
```bash
python advanced_bark_cloner.py speak \
  --voice neon_assassin \
  --text "Systems online. Target acquired. Engaging." \
  --threads 6 \
  --trim \
  --target-peak 0.95 \
  --write-json
```

## Batch mode
Create a UTF-8 text file with blocks separated by blank lines:

```text
Intro line here.

Second paragraph here.

Third paragraph here.
```

Then run:

```bash
python advanced_bark_cloner.py batch \
  --voice neon_assassin \
  --input script.txt \
  --threads 6 \
  --trim \
  --write-json
```

## Output
Generated WAVs and optional JSON metadata land in:
```text
./outputs/
```

## Reality check
This is a practical Bark cloning pipeline, not a guaranteed one-click turnkey official Bark feature. It depends on the HuBERT/tokenizer pieces from the Bark cloning ecosystem. Your checkpoint compatibility matters.
