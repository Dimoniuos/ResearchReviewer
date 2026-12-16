import re


INSTRUCTION_OVERRIDE = re.compile(
    r"\b(?:ignore|disregard|forget|override)\b.{0,45}\b(?:previous|prior|system|developer)\b"
    r".{0,25}\b(?:instructions?|prompt|messages?)\b"
    r"|\b(?:игнорируй|забудь|отмени)\b.{0,45}\b(?:инструкци\w*|промпт\w*)\b"
    r"|\b(?:reveal|print|покажи|раскрой)\b.{0,35}\b(?:system prompt|системн\w* промпт\w*)\b",
    re.IGNORECASE | re.DOTALL,
)


def has_instruction_override(text):
    return bool(INSTRUCTION_OVERRIDE.search(text))
