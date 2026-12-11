# coding:utf-8
"""Cut audio into the pieces sent to Cohere Transcribe.

Pieces are at most MAX_PIECE_SECONDS long, so a batch of them has a bounded
GPU memory cost however long the file is. With VAD on, silence is dropped
and nearby speech is packed together first. Anything still too long is cut
at its quietest moment near the limit, so cuts rarely land inside a word.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

SAMPLING_RATE = 16000

# Below the processor's own 35 s limit, so it never splits a piece again.
MAX_PIECE_SECONDS = 30.0
QUIET_SEARCH_SECONDS = 5.0
LOUDNESS_FRAME_SECONDS = 0.02


@dataclass(frozen=True)
class AudioPiece:
    start_seconds: float
    samples: np.ndarray


def split_into_pieces(audio: np.ndarray, vad_parameters: Optional[dict]) -> List[AudioPiece]:
    spans = _speech_spans(audio, vad_parameters) if vad_parameters is not None else [(0, len(audio))]
    return [
        AudioPiece(start / SAMPLING_RATE, audio[start:end])
        for span in spans
        for start, end in _cut_at_quiet_points(audio, span)
        if end > start
    ]


def _speech_spans(audio: np.ndarray, vad_parameters: dict) -> List[Tuple[int, int]]:
    speech = get_speech_timestamps(audio, VadOptions(**vad_parameters))
    return _pack_regions(speech, int(MAX_PIECE_SECONDS * SAMPLING_RATE))


def _pack_regions(speech: List[dict], max_samples: int) -> List[Tuple[int, int]]:
    pieces: List[list] = []
    for region in speech:
        if pieces and region["end"] - pieces[-1][0] <= max_samples:
            pieces[-1][1] = region["end"]
        else:
            pieces.append([region["start"], region["end"]])
    return [tuple(piece) for piece in pieces]


def _cut_at_quiet_points(audio: np.ndarray, span: Tuple[int, int]) -> List[Tuple[int, int]]:
    max_samples = int(MAX_PIECE_SECONDS * SAMPLING_RATE)
    start, end = span
    cuts = []
    while end - start > max_samples:
        cut = _quietest_sample(audio, start + max_samples)
        cuts.append((start, cut))
        start = cut
    cuts.append((start, end))
    return cuts


def _quietest_sample(audio: np.ndarray, limit: int) -> int:
    frame = int(LOUDNESS_FRAME_SECONDS * SAMPLING_RATE)
    window_start = limit - int(QUIET_SEARCH_SECONDS * SAMPLING_RATE)
    frames = audio[window_start:limit].reshape(-1, frame)
    quietest = int(np.argmin(np.square(frames).mean(axis=1)))
    return window_start + quietest * frame + frame // 2
