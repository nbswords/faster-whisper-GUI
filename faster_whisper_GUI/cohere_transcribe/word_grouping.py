# coding:utf-8
"""Turn Cohere's timed words into subtitle-sized segments.

Cohere Transcribe returns one transcript per audio chunk plus word timings,
not Whisper-style segments, so the GUI's subtitle writers need us to cut
the word stream into lines. Words carry their own leading space (see
timed_words), so lines are joined as-is.
"""

from dataclasses import dataclass
from typing import List, Tuple

from faster_whisper.transcribe import Word

from ..seg_ment import segment_Transcribe

SENTENCE_END_MARKS = (".", "?", "!", "。", "？", "！", "…")
CLAUSE_END_MARKS = (",", ";", ":", "，", "；", "：", "、")


@dataclass(frozen=True)
class SubtitleLineLimits:
    max_seconds: float = 7.0
    max_chars: int = 84
    max_silence_seconds: float = 0.8
    min_seconds_before_sentence_break: float = 1.0
    min_chars_before_clause_break: int = 42


LINE_LIMITS_SPACED = SubtitleLineLimits()
# Chinese and Japanese pack more meaning per character, so lines are shorter.
LINE_LIMITS_UNSPACED = SubtitleLineLimits(max_chars=36, min_chars_before_clause_break=18)


def group_words_into_segments(words: List[Word]) -> List[segment_Transcribe]:
    limits = LINE_LIMITS_SPACED if _mostly_spaced(words) else LINE_LIMITS_UNSPACED

    lines: List[List[Word]] = []
    current: List[Word] = []
    for word in words:
        if current and _is_natural_break(current, word, limits):
            lines.append(current)
            current = []
        elif current and _would_overflow(current, word, limits):
            finished, current = _split_at_last_punctuation(current)
            lines.append(finished)
        current.append(word)
    if current:
        lines.append(current)

    return [_to_segment(line) for line in lines]


def _mostly_spaced(words: List[Word]) -> bool:
    return sum(word.word.startswith(" ") for word in words[1:]) * 2 > len(words) - 1


def _is_natural_break(line: List[Word], next_word: Word, limits: SubtitleLineLimits) -> bool:
    last = line[-1]
    duration = last.end - line[0].start
    text_length = len(_join(line))
    rules = (
        next_word.start - last.end > limits.max_silence_seconds,
        _ends_with(last, SENTENCE_END_MARKS) and duration >= limits.min_seconds_before_sentence_break,
        _ends_with(last, CLAUSE_END_MARKS) and text_length >= limits.min_chars_before_clause_break,
    )
    return any(rules)


def _would_overflow(line: List[Word], next_word: Word, limits: SubtitleLineLimits) -> bool:
    text_length = len(_join(line + [next_word]))
    return next_word.end - line[0].start > limits.max_seconds or text_length > limits.max_chars


def _split_at_last_punctuation(line: List[Word]) -> Tuple[List[Word], List[Word]]:
    """Cut an overlong line after its last punctuation, so words (and CJK terms) stay whole."""
    for index in range(len(line) - 1, 0, -1):
        if _ends_with(line[index - 1], SENTENCE_END_MARKS + CLAUSE_END_MARKS):
            return line[:index], line[index:]
    return line, []


def _ends_with(word: Word, marks) -> bool:
    return word.word.strip().endswith(marks)


def _join(words: List[Word]) -> str:
    return "".join(word.word for word in words).strip()


def _to_segment(line: List[Word]) -> segment_Transcribe:
    return segment_Transcribe(
        start=line[0].start,
        end=line[-1].end,
        text=_join(line),
        words=line,
    )
