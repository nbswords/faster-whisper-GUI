# coding:utf-8
"""Run from the repo root: python -m unittest discover tests"""

import json
import unittest

import numpy as np

from faster_whisper.transcribe import Word

from faster_whisper_GUI.cohere_transcribe.model_ids import is_cohere_model
from faster_whisper_GUI.cohere_transcribe.script_language import guess_language_from_text
from faster_whisper_GUI.cohere_transcribe.speech_chunks import (
    MAX_PIECE_SECONDS, SAMPLING_RATE, _pack_regions, split_into_pieces)
from faster_whisper_GUI.cohere_transcribe.timed_words import words_from_alignment
from faster_whisper_GUI.cohere_transcribe.word_grouping import group_words_into_segments


def word(text, start, end):
    return Word(start=start, end=end, word=text, probability=1.0)


class WordsFromAlignmentTest(unittest.TestCase):
    def test_offsets_times_by_piece_start(self):
        alignment = {"text": "Hello there.", "chunks": [
            {"text": "Hello", "timestamp": (0.5, 0.9)},
            {"text": "there.", "timestamp": (1.0, 1.4)},
        ]}
        words = words_from_alignment(alignment, offset_seconds=10.0)
        self.assertEqual([(w.word, w.start, w.end) for w in words],
                         [("Hello", 10.5, 10.9), (" there.", 11.0, 11.4)])

    def test_reattaches_punctuation_the_aligner_dropped(self):
        alignment = {"text": "你好，世界。", "chunks": [
            {"text": "你好", "timestamp": (0.0, 0.5)},
            {"text": "世界", "timestamp": (0.6, 1.0)},
        ]}
        words = words_from_alignment(alignment, offset_seconds=0.0)
        self.assertEqual([w.word for w in words], ["你好，", "世界。"])

    def test_keeps_transcript_spacing_whatever_the_language_label(self):
        # English forced to Japanese: the aligner returns subword pieces without spaces.
        alignment = {"text": "Their thermal", "chunks": [
            {"text": "Their", "timestamp": (0.0, 0.3)},
            {"text": "ther", "timestamp": (0.3, 0.5)},
            {"text": "mal", "timestamp": (0.5, 0.7)},
        ]}
        words = words_from_alignment(alignment, offset_seconds=0.0)
        self.assertEqual(group_words_into_segments(words)[0].text, "Their thermal")


class GroupWordsTest(unittest.TestCase):
    def test_breaks_after_sentence_end(self):
        words = [word("One", 0, 0.5), word(" two.", 0.5, 1.2), word(" Three", 1.3, 1.8)]
        segments = group_words_into_segments(words)
        self.assertEqual([s.text for s in segments], ["One two.", "Three"])
        self.assertEqual((segments[0].start, segments[0].end), (0, 1.2))

    def test_breaks_at_long_silence(self):
        words = [word("a", 0, 0.2), word(" b", 3.0, 3.2)]
        self.assertEqual(len(group_words_into_segments(words)), 2)

    def test_overlong_line_splits_at_last_punctuation(self):
        # 8 s of speech with no pause: the 7 s limit forces a cut, placed after the comma.
        words = [word("在俄亥", 0, 2), word("俄州，", 2, 4), word("辛辛", 4, 6), word("纳提", 6, 8)]
        segments = group_words_into_segments(words)
        self.assertEqual([s.text for s in segments], ["在俄亥俄州，", "辛辛纳提"])

    def test_joins_chinese_without_spaces(self):
        words = [word("你好", 0, 0.5), word("世界", 0.5, 1.0)]
        self.assertEqual(group_words_into_segments(words)[0].text, "你好世界")


class SplitIntoPiecesTest(unittest.TestCase):
    def test_long_audio_is_cut_at_the_quiet_moment_near_the_limit(self):
        audio = np.ones(70 * SAMPLING_RATE, dtype=np.float32)
        audio[28 * SAMPLING_RATE:28 * SAMPLING_RATE + 640] = 0.0  # a 40 ms pause at 28 s
        pieces = split_into_pieces(audio, vad_parameters=None)
        self.assertTrue(all(len(p.samples) <= MAX_PIECE_SECONDS * SAMPLING_RATE for p in pieces))
        self.assertAlmostEqual(pieces[1].start_seconds, 28.0, delta=0.05)
        self.assertEqual(sum(len(p.samples) for p in pieces), len(audio))


class PackRegionsTest(unittest.TestCase):
    def test_packs_nearby_speech_up_to_limit(self):
        regions = [{"start": 0, "end": 10}, {"start": 15, "end": 25}, {"start": 40, "end": 50}]
        self.assertEqual(_pack_regions(regions, max_samples=30), [(0, 25), (40, 50)])


class LanguageAndModelIdTest(unittest.TestCase):
    def test_guess_language_from_script(self):
        self.assertEqual(guess_language_from_text("今日はいい天気です"), "ja")
        self.assertEqual(guess_language_from_text("今天天气很好"), "zh")
        self.assertEqual(guess_language_from_text("안녕하세요"), "ko")
        self.assertEqual(guess_language_from_text("Hello"), "en")

    def test_recognises_cohere_repo_ids(self):
        self.assertTrue(is_cohere_model("CohereLabs/cohere-transcribe-2.0-nano"))
        self.assertFalse(is_cohere_model("large-v3"))


class ShippedDefaultsTest(unittest.TestCase):
    """The tracked default settings must work on anyone's machine."""

    def setUp(self):
        from faster_whisper_GUI.config_file import DEFAULT_CONFIG_FILE
        with open(DEFAULT_CONFIG_FILE, encoding="utf8") as config_file:
            defaults = json.load(config_file)
        self.model_param = defaults["model_param"]
        self.setting = defaults["setting"]

    def test_default_model_is_cohere(self):
        from faster_whisper_GUI.config import Model_names
        self.assertTrue(is_cohere_model(Model_names[self.model_param["modelName"]]))

    def test_no_machine_specific_paths(self):
        self.assertFalse(self.model_param["localModel"])
        self.assertEqual(self.model_param["model_path"], "")
        self.assertEqual(self.model_param["download_root"], "")

    def test_no_access_token(self):
        self.assertEqual(self.setting["huggingface_user_token"], "")


if __name__ == "__main__":
    unittest.main()
