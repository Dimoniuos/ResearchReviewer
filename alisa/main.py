from __future__ import annotations

import argparse

DEFAULT_DESTINATION = "Сочи"


def greet(name: str, destination: str = DEFAULT_DESTINATION) -> str:
    return (
        f"Привет, {name}! Я Алиса, твой ассистент по поиску авиабилетов.\n"
        f"Пока я ещё ничего не умею искать по-настоящему, но уже готова "
        f"обсудить рейсы до города {destination}."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Алиса - hello-world (Неделя 1)")
    parser.add_argument("--name", default="студент", help="Как к вам обращаться")
    parser.add_argument(
        "--destination",
        default=DEFAULT_DESTINATION,
        help="Город назначения по умолчанию для примера",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    print(greet(args.name, args.destination))


if __name__ == "__main__":
    main()
