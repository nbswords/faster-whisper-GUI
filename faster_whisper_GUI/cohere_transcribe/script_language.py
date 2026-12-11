# coding:utf-8
"""Best-effort language label for "Auto" mode.

Cohere Transcribe auto-detects the language but does not report which one,
while the GUI needs a label (Chinese script conversion, word spacing,
VTT/SMI headers). Writing systems identify most of the supported languages;
Latin-script text cannot be told apart this way and is labelled English.
"""

import re

FALLBACK_LANGUAGE = "en"

# Checked in order: kana before Han so Japanese with kanji is not labelled Chinese.
SCRIPT_PATTERNS = (
    ("ja", re.compile(r"[぀-ヿ]")),
    ("ko", re.compile(r"[가-힯]")),
    ("zh", re.compile(r"[一-鿿]")),
    ("ar", re.compile(r"[؀-ۿ]")),
    ("el", re.compile(r"[Ͱ-Ͽ]")),
)

VIETNAMESE_ONLY_LETTERS = re.compile(r"[ăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.IGNORECASE)


def guess_language_from_text(text: str) -> str:
    for language, pattern in SCRIPT_PATTERNS:
        if pattern.search(text):
            return language
    if VIETNAMESE_ONLY_LETTERS.search(text):
        return "vi"
    return FALLBACK_LANGUAGE
