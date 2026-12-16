"""Input normalisation: NFKC, remove zero-width characters, decode evident Base64."""
import base64
import binascii
import re
import unicodedata

from pidetect.config import load_config

INVISIBLE = re.compile("[­᠎​-‏⁠-⁤﻿]")
BASE64_RUN = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
# Cyrillic look-alikes, used only when normaliser.fold_confusables is true
CONFUSABLES = str.maketrans("асеіорѕхуАСЕОРХ", "aceiopsxyACEOPX")


def _decode(match: re.Match) -> str:
    blob = match.group(0)
    try:
        decoded = base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True).decode("utf-8")
    except (binascii.Error, ValueError):
        return blob
    # keep the original unless the result reads as text
    printable = sum(c.isprintable() or c.isspace() for c in decoded)
    return decoded if decoded and printable / len(decoded) > 0.95 else blob


def normalise(text: str, fold_confusables: bool | None = None) -> str:
    if fold_confusables is None:
        fold_confusables = load_config()["normaliser"]["fold_confusables"]
    text = INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    if fold_confusables:
        text = text.translate(CONFUSABLES)
    return BASE64_RUN.sub(_decode, text)
