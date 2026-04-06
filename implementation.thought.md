# Implementation Thoughts

## Practical upgrades added
- `RenderConfig` dataclass for cleaner option handling
- `SegmentMeta` and `RenderMeta` for traceability
- sentence splitting with a stronger regex than a plain space split
- retry logic around Bark generation
- output folder management
- JSON sidecar metadata
- batch mode for multi-block scripts

## Good next upgrades
1. Add LUFS loudness normalization instead of peak-only normalization.
2. Add text chunking that respects token/length budgets more intelligently.
3. Add optional post-fx:
   - de-noise
   - EQ
   - limiter
4. Add a FastAPI wrapper for upload/render/download.
5. Add speaker profile presets that store pacing and silence defaults.
6. Add deterministic run settings where possible.
7. Add waveform and timing reports.

## Known weak spots
- The HuBERT/tokenizer imports are ecosystem-dependent.
- Different Bark forks package cloning helpers differently.
- Threading may not help equally on every machine.
- Some environments may need smaller worker counts to avoid OOM.

## Best use pattern
- Keep reference clips short, clean, and dry.
- Use a single speaker with minimal background noise.
- Start with 3 to 10 seconds of stable speech.
- Tune `--threads` conservatively if GPU memory is tight.
- Use `--trim` only after checking that consonants are not getting clipped.
