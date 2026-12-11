# Cohere Transcribe 2.0 in FasterWhisperGUI

This branch adds [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
as a second speech-recognition backend next to faster-whisper.

## Setup (Windows)

Requires [uv](https://docs.astral.sh/uv/) (it fetches Python 3.12 itself).

```powershell
.\setup_env.ps1                 # NVIDIA GPU with a recent driver (CUDA 12.8 build)
.\setup_env.ps1 -Torch cu126    # NVIDIA GPU with an older driver
.\setup_env.ps1 -Torch cpu      # no NVIDIA GPU (slow, uses float32)
.\run_gui.ps1
```

Both scripts take `-VenvDir <path>` to put the environment somewhere other than
`.venv` next to them.

Cohere Transcribe needs Python 3.11 or newer and a transformers build from the
main branch, so this branch runs from source instead of the packaged exe.

## Settings file

Defaults ship in `fasterWhisperGUIConfig.default.json`: no machine-specific
paths, Cohere Transcribe 2.0 preselected, and an empty download folder, which
the GUI resolves to your own `~/.cache/huggingface/hub`. Your choices are saved
on exit to `fasterWhisperGUIConfig.json`, which is git-ignored, so personal
paths and tokens never end up in a commit. Delete that file to return to the
defaults.

## Using it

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
4. VAD (optional) drops silence before transcribing. Either way, audio is cut
   into pieces of at most 30 s at quiet moments and processed 8 at a time, so
   GPU memory stays flat however long the file is (about 5 GB for the 2B model).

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
