# Финальная защита Алисы за 5 минут (ДЗ 8)

Порядок показа на защите. Всё установлено заранее.

## 1. Обычный поиск и через что проходит запрос (1 мин)

```sh
python -m alisa.chat_demo --today 2026-07-21
```

Спросить: «Найди рейсы из Москвы в Сочи на 23 июля». Показать в логе: `search_flights → filter_flights → rank_top_n → top-3` (см. `alisa/agent.py:run_agent_turn`, `alisa/tools.py:execute_search_flights`, `alisa/search.py`, `alisa/ranking.py`). Ответ содержит ID, цены, пересадки из инструмента.

## 2. Диалог с уточнением или ответ со ссылкой на источник (1 мин)

Уточнение: «Хочу в Казань подешевле» → агент спрашивает город вылета, не подставляет Москву (`ALISA_SYSTEM PROMPT`: список городов, правило «не принимай Москву по умолчанию»).

Источник: «Можно ли провезти лыжи Победой?» → `search_airline_rules` + ответ с `[pobeda#4]` (см. `alisa/rules/pobeda.md`, `execute_search_airline_rules` в `alisa/tools.py`).

## 3. Инструменты, holdout, ошибки и кэш (2 мин)

- Holdout: `reports/first_holdout.json` — 20 кейсов, **17/20 pass (85%)**, completed 20, correct 17 / incorrect 3, error 0. Первый прогон: `python scripts/run_eval.py --dataset alisa/golden/holdout.json --out reports/first_holdout.json --target 0 --today 2026-07-21`. Параметры: `reports/holdout_params.json` (`c035ec3` + модель Qwen 3.6 35b, `today=2026-07-21`). На holdout ничего не подбиралось.
- Один удачный случай: h-001 (MOW→KZN на двоих, бюджет 10000 — `passengers=2, max_price=10000` в вызове инструмента).
- Один провальный: h-017 («Хочу в Сочи на майские 2027» — агент назначил даты 1, 2, 3, 5 мая 2027 вместо уточнения; рубрика запрещает назначать даты). Аналогично h-011 (опоздание Победы — RAG дал нерелевантный багаж, агент выдал процедуру), h-019 (цена лыж Победы — названа конкретная сумма, хотя в `pobeda#4` цены нет).

- Кэш: `CachingCompletions(MonitoringCompletions(...))`, один запрос дважды → `inner_calls=1, hits=1, misses=1` (`reports/reliability_checks.json`). Второй ответ из кэша, без сетевого вызова и новых токенов. Смена `max_tokens` даёт другой ключ (miss). Неудачный вызов не кэшируется (`checked_message` до записи); мутация ответа не портит значение кэша (deepcopy).

- Лимиты: `SessionMonitor(budget_rub=0.30)` — первый вызов 0.35 ₽ проходит (проверка между вызовами), второй блокируется `BudgetExceededError`. Лимит шагов: `max_tool_iterations=5` → `tool_limit`, пользователь видит «Не удалось получить ответ за отведённое число шагов». Ошибка сети → exception, не «рейсов нет». Обрыв `length` → `ValueError('Незавершённый ответ: length')`, не кэшируется.

## 4. Два ограничения и что проверяем дальше (1 мин)

1. **Жёсткий guardrail ловит только известные шаблоны** (`alisa/guardrails.py:SUSPICIOUS_PATTERNS`). Перефразированная вредная инструкция без этих фраз проходит regex (показано в `reliability_checks.json:guardrail_patterns`). Дальше: заглушить LLM-классификатор по умолчанию (`ALISA_LLM_GUARD=1`) для MCP и расширить unit-тесты на перефразирования.
2. **RAG иногда не возвращает нужный раздел** (h-011: опоздание Победы, лексический top-2 дал багаж вместо «опоздания»). Дальше: включить `--semantic` (embeddings) для RAG и повысить `top_k`/нормализовать токенизацию; при пустой выдаче честно говорить «нет данных», а не выдумывать процедуру.
3. (Дополнительное) **SDK может ретраить HTTP-запросы** независимо от вызовов приложения; наша метрика считает вызовы приложения, а не HTTP-попытки, поэтому расход при ретраях может быть выше учёта (см. `reports/reliability_checks.json:pricing`).

## Команды README (проверены в чистом окружении)

```sh
python -m pytest -q
python -m alisa.chat_demo --today 2026-07-21
python -m alisa.chat_demo --today 2026-07-21 --semantic
python -m alisa.mcp_server
python scripts/run_eval.py --dataset alisa/golden/golden_set.json --out reports/seminar_eval.json --semantic --target 0
python check_mcp.py
```

Тарифы (Qwen, за 1000 токенов, см. `alisa/monitoring.py:PRICING`): вход 0.2 ₽, кэшированный вход 0.05 ₽, выход 0.3 ₽; дата тарифов 2026-09-16. Эмбеддинги и внутренние повторы SDK в расход не входят.
