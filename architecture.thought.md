# Architecture Thoughts

## Goal
Turn the original lightweight Bark TTS snippet into a fuller cloning-and-rendering workflow that is still easy to run in a code-interpreter style environment.

## Core design
The flow is split into two separate concerns:

1. **Clone**
   - load a reference WAV
   - resample and convert it for the Bark codec
   - run HuBERT to extract semantic vectors
   - tokenize those vectors into semantic tokens
   - encode the waveform into Bark codec prompts
   - save a Bark history prompt `.npz`

2. **Render**
   - split input text into sentence-sized chunks
   - run Bark generation in parallel where possible
   - normalize each chunk
   - optionally trim leading/trailing silence
   - insert sentence pauses
   - concatenate into a final WAV
   - optionally write metadata JSON

## Why this structure
The original code mixed one-off TTS generation with playback. For a more advanced setup, cloning needs to be a reusable first-class step, and rendering needs operational features like retries, batch mode, and metadata.

## Important tradeoffs
- Parallel Bark generation can improve throughput, but it may increase memory pressure.
- Peak normalization is simple and predictable, but not the same thing as true loudness normalization.
- Silence trimming helps pacing, but aggressive trimming can make speech sound clipped.
- Bark cloning quality depends heavily on the reference sample quality and checkpoint compatibility.
