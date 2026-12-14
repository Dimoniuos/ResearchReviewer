from __future__ import annotations

import argparse
import logging
from datetime import date

from alisa.config import build_client
from alisa.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--today", type=date.fromisoformat, default=date.today())
    args = parser.parse_args()
    try:
        client = build_client()
    except RuntimeError as exc:
        print(exc)
        return
    result = run_pipeline(
        "Хочу дешёвый рейс из Москвы в Сочи послезавтра на двоих, "
        "пересадка не больше 3 часов",
        client,
        today=args.today,
    )
    print(f"Найдено кандидатов после фильтров: {result['candidates_count']}")
    print("Топ-3:")
    for f in result["top3"]:
        print(f"  {f['airline']} - {f['price']}₽, пересадка {f['layover_hours']} ч")
    print("\nОбъяснение от LLM:")
    print(result["explanation"])


if __name__ == "__main__":
    main()
