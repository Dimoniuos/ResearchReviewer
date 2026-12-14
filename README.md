# Неделя 8. Кэш, guardrails, мониторинг и сбои

Эта папка запускается самостоятельно. `end` - результат семинара.

## Эксперимент: проверка научных утверждений (ветка week-09)

В этой копии добавлен независимый модуль `alisa.claim_pipeline`: он принимает утверждение и готовые фрагменты RAG с ID источников, а затем запускает одну сбалансированную проверку (`single_agent`) либо двух аналитиков — за и против/ограничения — и синтезатор (`two_agents`). Оба режима получают одинаковый список свидетельств, что позволяет сравнивать именно стратегию агентов. Результат структурирован; несуществующие ID источников отклоняются валидатором.

Минимальный вызов из Python:

```python
from alisa.config import build_client
from alisa.claim_pipeline import run_claim_pipeline

result = run_claim_pipeline(
    "Пример научного утверждения",
    [
        {"source": "paper-01#results", "text": "Фрагмент статьи..."},
        {"source": "paper-02#limitations", "text": "Ограничения исследования..."},
    ],
    build_client(),
    mode="two_agents",  # либо single_agent
)
```

Retrieval пока передаётся извне: подключите здесь корпус/RAG вашей команды и передавайте стабильные идентификаторы статей. Проверка source ID ловит выдуманные ссылки, но сама по себе не доказывает, что цитируемый фрагмент действительно логически подтверждает вывод; нужна оценка на эталонных вопросах/ручная проверка. Тесты пайплайна без сети: `python -m pytest tests/test_claim_pipeline.py -q`.

## Окружение

Используем Anaconda и окружение alisa-course с Python 3.11+. Из папки проекта выполните:

```sh
conda activate alisa-course
python -m pip install -r requirements.txt
pre-commit install
pre-commit run --all-files
python -m pytest -v
```

Окружение создаём один раз на курс: `conda create -n alisa-course python=3.11 -y`. Если оно уже есть, повторно создавать его не нужно. В VS Code выберите интерпретатор alisa-course. Тесты не используют сеть.

pre-commit подключаем после клонирования Git-репозитория. Перед полной проверкой добавьте новые файлы через git add; после автоматических исправлений проверьте git diff и повторите проверку.

## Настройки AI Studio

Для живых вызовов скопируйте .env.example в .env и заполните YANDEX_API_KEY и YANDEX_FOLDER_ID. Каталог курса - b1g2nmouoqmm7cvn0f48; если используете свой, замените его. Ключ в репозиторий не добавляйте. Для генерации используется Qwen 3.6 35B: gpt://<каталог>/qwen3.6-35b-a3b/latest. SDK openai - открытая библиотека, запросы идут в https://ai.api.cloud.yandex.net/v1. Reasoning включён по умолчанию; none используется только в сравнении ДЗ 2.

```sh
python -m alisa.chat_demo --today 2026-07-21
python -m alisa.chat_demo --today 2026-07-21 --semantic
python -m alisa.mcp_server
python scripts/run_eval.py --dataset alisa/golden/golden_set.json --out reports/seminar_eval.json --semantic --target 0
```

`--semantic` включает пару text-embeddings-v2-doc/latest и text-embeddings-v2-query/latest с dimensions=256. Без флага поиск лексический. Все авиабилеты и правила - учебные данные.

Для MCP stdio используйте абсолютный путь к Python и корню проекта. ALISA_SEMANTIC=1 включает настоящие embeddings в сервере. stdout занят протоколом; диагностика идёт в stderr.  .codeassistant/mcp.example.json - образец, пути необходимо заменить.

Восьмая неделя: ALISA_LLM_GUARD=1 включает модельную проверку текста в MCP. В агенте она включена по умолчанию. Регулярки выполняются в общей функции tools.py. Оценка стоимости по usage не включает отдельные embeddings-вызовы и неизвестный расход неуспешных HTTP-попыток.

Отчёты с существующими именами не перезаписывайте.
