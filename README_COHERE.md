# Cohere Transcribe 2.0 in FasterWhisperGUI

This branch adds [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
as a second speech-recognition backend next to faster-whisper.

## Setup (Windows, NVIDIA GPU)

```powershell
.\setup_env.ps1      # Python 3.12 venv in .venv, CUDA torch, transformers from git main
.\run_gui.ps1
```

Cohere Transcribe needs Python 3.11 or newer and a transformers build from the
main branch, so this branch runs from source instead of the packaged exe.

## Using it

0. **Model parameters** page → set *Download cache dir* once to your Hugging
   Face cache (e.g. `C:/Users/<you>/.cache/huggingface/hub`); the bundled
   default config points at the upstream author's machine.
1. **Model parameters** page → *Online model* → choose
   `CohereLabs/cohere-transcribe-2.0` (2B, best quality) or
   `CohereLabs/cohere-transcribe-2.0-nano` (450M, faster). A local folder with a
   downloaded Cohere model also works via *Local model*.
2. Precision: `bfloat16` (recommended) or `float16`; `float32` on CPU. Int8
   types fall back to bfloat16.
3. **Transcription parameters** → language. Supported: ar, de, el, en, es, fr,
   it, ja, ko, nl, pl, pt, vi, zh. Pick the language when you know it; *Auto*
   lets the model detect it, but the label shown is a guess from the script
   (Latin-script text is labelled English).
4. VAD (optional) drops silence and lets the GUI batch speech pieces for speed.
   Without VAD the model splits long audio at quiet points by itself.

Subtitle lines are built from Cohere's 10 ms word timestamps (break at sentence
ends, pauses over 0.8 s, 7 s or ~84 characters per line).

## Dependency notes

- faster-whisper 1.1.1 (numpy 2 compatible). It renamed the VAD option
  `onset` to `threshold`, so the GUI now sends `threshold`.
- PyAV is kept below 14: faster-whisper still passes an argument newer PyAV
  removed.
- Loading a Cohere repo id with `local_files_only` makes the current
  transformers build pick the wrong alignment tokenizer; the backend therefore
  resolves the repo to its local snapshot folder first and loads from there.

## What is ignored with Cohere models

Whisper-only decoding settings (beam size, temperature, prompts, hotwords,
translate-to-English, etc.) do not apply; Cohere decodes greedily and cannot
translate. The WhisperX alignment / diarization and all subtitle outputs work
as before.
