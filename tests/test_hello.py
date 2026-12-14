from alisa.main import DEFAULT_DESTINATION, greet


def test_greet_contains_name():
    message = greet("Аня")
    assert "Аня" in message


def test_greet_uses_default_destination_by_default():
    message = greet("Аня")
    assert DEFAULT_DESTINATION in message


def test_greet_uses_custom_destination():
    message = greet("Аня", destination="Казань")
    assert "Казань" in message
