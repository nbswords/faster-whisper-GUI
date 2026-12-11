# coding:utf-8
"""Cohere Transcribe 2.0 behind faster-whisper's `transcribe()` interface.

TranscribeWorker calls `model.transcribe(audio=..., language=..., ...)` and
reads `(segments, info)` back; this class answers the same call so the rest
of the GUI (tables, WhisperX, subtitle writers) works unchanged.
"""

import os
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import torch
from faster_whisper import decode_audio
from huggingface_hub import snapshot_download
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from ..seg_ment import segment_Transcribe
from .model_ids import SUPPORTED_LANGUAGES
from .script_language import guess_language_from_text
from .speech_chunks import SAMPLING_RATE, AudioPiece, split_into_pieces
from .timed_words import words_from_alignment
from .word_grouping import group_words_into_segments

# Skips the repo's README images and test audio.
MODEL_FILE_PATTERNS = ["*.json", "*.safetensors", "*.jinja", "alignment_tokenizer/*"]

PIECES_PER_BATCH = 8
TRANSCRIPT_MODE = "verbatim"

# The GUI offers CTranslate2 compute types; torch runs these dtypes instead.
TORCH_DTYPE_FOR_COMPUTE_TYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "int8_float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int8_bfloat16": torch.bfloat16,
}
GPU_DEFAULT_DTYPE = torch.bfloat16


@dataclass(frozen=True)
class CohereLoadOptions:
    model_name_or_path: str
    device: str
    device_index: int
    compute_type: str
    download_root: Optional[str]
    local_files_only: bool


@dataclass
class CohereTranscriptionInfo:
    """The fields of faster-whisper's TranscriptionInfo that the GUI reads."""

    language: str
    language_probability: float
    duration: float
    duration_after_vad: float


class CohereTranscribeModel:
    def __init__(self, options: CohereLoadOptions):
        self.device = _torch_device(options.device, options.device_index)
        self.dtype = _torch_dtype(options.compute_type, self.device)
        model_dir = _local_model_dir(options)
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, dtype=self.dtype).to(self.device)
        self.model.eval()
        print(f"Cohere Transcribe loaded on {self.device} as {self.dtype}")

    def transcribe(
        self,
        audio: str,
        language: Optional[str] = None,
        task: str = "transcribe",
        vad_filter: bool = False,
        vad_parameters: Optional[dict] = None,
        **_whisper_only_options,
    ) -> Tuple[Iterator[segment_Transcribe], CohereTranscriptionInfo]:
        _warn_about_unsupported_requests(language, task)
        requested_language = language if language in SUPPORTED_LANGUAGES else None

        samples = decode_audio(audio, sampling_rate=SAMPLING_RATE)
        pieces = split_into_pieces(samples, vad_parameters if vad_filter else None)
        batches = [pieces[i:i + PIECES_PER_BATCH] for i in range(0, len(pieces), PIECES_PER_BATCH)]

        # The first batch runs now: in Auto mode its text is what names the language.
        first_batch = self._transcribe_batch(batches[0], requested_language) if batches else []
        language_label = requested_language or guess_language_from_text(
            " ".join(alignment["text"] for alignment, _ in first_batch)
        )
        info = CohereTranscriptionInfo(
            language=language_label,
            language_probability=1.0,
            duration=len(samples) / SAMPLING_RATE,
            duration_after_vad=sum(len(piece.samples) for piece in pieces) / SAMPLING_RATE,
        )
        segments = self._segments(first_batch, batches[1:], requested_language)
        return segments, info

    def _segments(self, first_batch, later_batches, requested_language) -> Iterator[segment_Transcribe]:
        yield from _segments_of_batch(first_batch)
        # Lazy, so the worker's cancel check runs between batches.
        for batch in later_batches:
            yield from _segments_of_batch(self._transcribe_batch(batch, requested_language))

    @torch.inference_mode()
    def _transcribe_batch(self, pieces: List[AudioPiece], language: Optional[str]) -> List[tuple]:
        inputs = self.processor.apply_transcription_request(
            [piece.samples for piece in pieces],
            language=language,
            transcript_mode=TRANSCRIPT_MODE,
        ).to(self.device, dtype=self.dtype)
        outputs = self.model.generate(**inputs, return_alignment_logits=True)
        row_texts = self.processor.decode(outputs.sequences, skip_special_tokens=True)
        alignments = self.processor.align_word_timestamps(
            row_texts,
            outputs.alignment_logits,
            inputs["attention_mask"],
            language=language,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        return list(zip(alignments, pieces))


def _segments_of_batch(transcribed: List[tuple]) -> Iterator[segment_Transcribe]:
    for alignment, piece in transcribed:
        words = words_from_alignment(alignment, offset_seconds=piece.start_seconds)
        if words:
            yield from group_words_into_segments(words)
        elif alignment["text"].strip():
            yield _untimed_piece_segment(alignment["text"], piece)


def _untimed_piece_segment(text: str, piece: AudioPiece) -> segment_Transcribe:
    """Keeps text the aligner could not time, spread over its whole piece."""
    end = piece.start_seconds + len(piece.samples) / SAMPLING_RATE
    return segment_Transcribe(start=piece.start_seconds, end=end, text=text.strip(), words=[])


def _local_model_dir(options: CohereLoadOptions) -> str:
    # Loading by repo id with local_files_only makes transformers miss the
    # alignment_tokenizer/ subfolder and silently use the wrong vocabulary,
    # so always load from a folder on disk.
    if os.path.isdir(options.model_name_or_path):
        return options.model_name_or_path
    return snapshot_download(
        options.model_name_or_path,
        cache_dir=options.download_root or None,
        local_files_only=options.local_files_only,
        allow_patterns=MODEL_FILE_PATTERNS,
    )


def _torch_device(device: str, device_index: int) -> torch.device:
    if device == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda", device_index)


def _torch_dtype(compute_type: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    return TORCH_DTYPE_FOR_COMPUTE_TYPE.get(compute_type, GPU_DEFAULT_DTYPE)


def _warn_about_unsupported_requests(language: Optional[str], task: str) -> None:
    if language and language not in SUPPORTED_LANGUAGES:
        print(f"  Cohere Transcribe does not support language '{language}'; detecting it automatically instead.")
    if task == "translate":
        print("  Cohere Transcribe cannot translate; transcribing in the spoken language instead.")
