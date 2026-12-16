from types import SimpleNamespace


def as_client(completions):
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def read_field(source, name, default=None):
    value = source.get(name, default) if isinstance(source, dict) else getattr(source, name, default)
    return default if value is None else value


def checked_message(response):
    choices = read_field(response, "choices")
    if not choices:
        raise ValueError("API не вернул choices")
    choice = choices[0]
    message = read_field(choice, "message")
    if (read_field(choice, "finish_reason") != "stop" or read_field(message, "refusal")
            or read_field(message, "tool_calls") or not read_field(message, "content")):
        raise ValueError("Модель не вернула завершённый текстовый ответ")
    return message
