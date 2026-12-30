
import re
import unicodedata


def normalize_arabic_text(text):

    if not isinstance(text, str):
        return ""

    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # Remove Arabic diacritics
    text = re.sub(
        r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]",
        "",
        text
    )

    # Remove Tatweel
    text = text.replace("\u0640", "")

    # Normalize Alef variations
    text = re.sub(r"[أإآٱ]", "ا", text)

    # Normalize Alef Maqsura
    text = text.replace("ى", "ي")

    # Normalize Arabic and Persian digits to Western digits
    arabic_digits = "٠١٢٣٤٥٦٧٨٩"
    persian_digits = "۰۱۲۳۴۵۶۷۸۹"

    translation = str.maketrans(
        arabic_digits + persian_digits,
        "01234567890123456789"
    )

    text = text.translate(translation)

    # Remove punctuation and symbols
    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text
