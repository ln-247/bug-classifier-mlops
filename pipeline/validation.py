def validate_text(text):
    if not isinstance(text, str):
        raise ValueError("Text must be a string")

    if not text.strip():
        raise ValueError("Text must not be empty")

    return text.strip()