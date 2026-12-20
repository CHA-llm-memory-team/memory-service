# Память для агента

Сервис сохраняет факты в SQLite, возвращает их с источниками и исключает удалённые значения до вызова модели. Поддерживает ограниченный набор русских формулировок.

[Отчёт и разбор ошибок](design_doc.md) · [Решения](adr/) · [Дашборд](results/dashboard.html) · [Результаты по повторам](results/dev.json)

## Демонстрация

Откройте скачанный `results/dashboard.html` в браузере. Страница работает без сервера. В первом прогоне выберите `kt1-13`, переключите «История» и «Сервис». Увидите, какой контекст получила одна и та же Qwen после удаления.

Для живого показа нужен Python 3.11–3.13. При первом запуске tiktoken загружает таблицу o200k_base в `.cache/tiktoken`. Дальше демо и повтор записанных ответов работают без сети.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m memory.demo
python -m bench.replay 61521f70
```

В PowerShell создайте окружение через `py -3.13 -m venv .venv`, активируйте `.venv/Scripts/Activate.ps1` и используйте `python -X utf8`. Демо создаёт временную базу, показывает обновление, блокировку подмены, удаление и повтор события после перезапуска.

## Что показал эксперимент

На 70 открытых историях КТ2 есть 100 вопросов. В первом прогоне локальная Qwen прошла автоматическую проверку статуса и значений в 61 случае с историей, в 74 с адаптером mem0 и в 90 с сервисом. Средняя память сократилась со 175,42 до 20,78 токена. На 36 отдельных вопросах с длинной историей клиент на правилах дал соответственно 12, 36 и 36 строгих совпадений.

Это открытые синтетические данные. Условия отличаются от плана КТ2. Закрытые 30 историй отсутствуют, экспертной оценки сгенерированных ответов нет. Подробности и границы выводов приведены в [разделах 7–10](design_doc.md#7-методика).

## Проверка и новый прогон

```bash
python eval/check_kt2.py
python eval/validate.py
python -m unittest discover -s eval
python -m bench.replay
python -m bench.run --systems history service
```

Последняя команда пишет новые трассы в `eval/runs/dev`. Для сравнения с mem0 и отдельного опыта с длинной историей выполните следующие команды.

```bash
python -m pip install -r requirements-comparison.txt
python -m bench.run --systems history mem0 service
python -m bench.run --systems history mem0 service --split stress
```

Для повторения генерации на Apple Silicon создайте отдельное окружение с MLX. Модель занимает около 840 МБ. Команда `bench.report` перезаписывает опубликованный снимок `results/`, выполняйте её в рабочей копии после обоих прогонов. Без MLX можно пересобрать только результаты правил командой `python -m bench.report`.

```bash
python3 -m venv .cache/agent
.cache/agent/bin/python -m pip install mlx-lm==0.32.2 mlx==0.33.0 transformers==5.27.1 huggingface-hub==2.8.0
HF_HOME=.cache/hf .cache/agent/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("mlx-community/Qwen2.5-1.5B-Instruct-4bit", revision="8b403126fc14f14cfc99bb4cfa72ecbc129ea677", allow_patterns=["*.json","*.safetensors","merges.txt","*.jinja"])'
HF_HOME=.cache/hf HF_HUB_OFFLINE=1 .cache/agent/bin/python -m bench.qwen --repeat 3
python -m bench.report --qwen
```

Если хранитель восстановит оригинальный `eval/.private/kt2-holdout-v1.zip`, отдельный запуск `python -m bench.run --systems history mem0 service --split heldout --unlock-kt4` проверит SHA-256 и оценит клиент на правилах. Содержимое и ответы закрытого набора в Git не попадают.

## Подключение агента

Для доверенного локального процесса есть [Python API](memory/service.py) и JSONL. Пример для bash после активации окружения:

```bash
python -m memory --db .cache/example.sqlite3 --tenant demo --subject ann --tree work <<'JSONL'
{"op":"create_tree","tenant_id":"demo","subject_id":"ann","tree_id":"work","operation_id":"c","name":"Работа"}
{"op":"ingest","tenant_id":"demo","subject_id":"ann","tree_id":"work","event_id":"a","occurred_at":"2026-12-01T10:00:00Z","text":"Порт сервиса — 9092."}
{"op":"query","tenant_id":"demo","subject_id":"ann","allowed_tree_ids":["work"],"text":"Какой порт сервиса?","now":"2026-12-01T11:00:00Z","token_budget":128}
JSONL
```

Организацию, владельца, деревья и канал задаёт вызывающая программа. Не выдавайте конечному пользователю доступ к файлу SQLite или параметрам запуска.
