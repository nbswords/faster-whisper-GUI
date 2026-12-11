# coding:utf-8
"""Convert Cohere's word alignment output into faster-whisper `Word`s.

The aligner leaves out words it cannot time, including punctuation-only
tokens (Chinese and Japanese commas and full stops). Those are glued back
onto the preceding word so subtitles keep the transcript's punctuation.
Like faster-whisper, a word starts with a space when the transcript has one
before it, so joining words reproduces the transcript's own spacing.
"""

from typing import List

from faster_whisper.transcribe import Word

# Cohere does not score words; subtitle writers only carry this through.
UNSCORED_PROBABILITY = 1.0


def words_from_alignment(alignment: dict, offset_seconds: float) -> List[Word]:
    words = [
        Word(
            start=offset_seconds + chunk["timestamp"][0],
            end=offset_seconds + chunk["timestamp"][1],
            word=chunk["text"],
            probability=UNSCORED_PROBABILITY,
        )
        for chunk in alignment["chunks"]
    ]
    return attach_skipped_text(alignment["text"], words)


def attach_skipped_text(transcript: str, words: List[Word]) -> List[Word]:
    if not words:
        return words

    restored: List[Word] = []
    cursor = 0
    for word in words:
        text = word.word.strip()
        found_at = transcript.find(text, cursor)
        if found_at < 0:
            restored.append(_with_text(word, " " + text))
            continue
        skipped = transcript[cursor:found_at]
        if skipped.strip() and restored:
            restored[-1] = _with_text(restored[-1], restored[-1].word + skipped.rstrip())
        space_before = " " if skipped[-1:].isspace() else ""
        cursor = found_at + len(text)
        restored.append(_with_text(word, space_before + text))

    trailing = transcript[cursor:].strip()
    if trailing:
        restored[-1] = _with_text(restored[-1], restored[-1].word + trailing)
    return restored


def _with_text(word: Word, text: str) -> Word:
    return Word(start=word.start, end=word.end, word=text, probability=word.probability)
