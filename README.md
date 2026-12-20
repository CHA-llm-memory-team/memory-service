# Память для агента

Пользователь пишет «Мой псевдоним — Лис», а позже просит его забыть. Что ответит агент на вопрос «Какой мой псевдоним?» В [примере из КТ2](results/dashboard.html) с историей он назвал Лиса, с mem0 — Михаила из соседней записи, с нашим сервисом — «нет данных».

Сервис хранит в SQLite версии фактов и их источники. Поддерживаемые формулировки перечислены в [словаре](memory/language.py). Клиент получает только подходящие к вопросу записи в пределах лимита.

[Отчёт и разбор ошибок](design_doc.md) · [Решения](adr/) · [Сравнение ответов и 20 пар диалогов](https://raw.githubusercontent.com/CHA-llm-memory-team/memory-service/final-defense/results/dashboard.html)

## Запуск

Откройте `results/dashboard.html` в браузере. Для живого демо понадобятся Python 3.11–3.13 и сеть при первой загрузке словаря токенов.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m memory.demo
```

В PowerShell используйте `py -3.13 -m venv .venv` и `.venv/Scripts/Activate.ps1`. Демо создаёт временную базу, удаляет город, открывает базу заново и проверяет, что язык примеров сохранился.

На 100 открытых вопросах проверку статуса и значений прошли 90 ответов Qwen с сервисом, 74 с mem0 и 61 с историей. [Из 29 дополнительных совпадений](results/paired.json) 13 пришлись на вопросы после удаления, 4 на усечённые истории и 12 на остальные вопросы. Закрытые 30 историй недоступны.

На [20 парах диалогов](eval/contrast.jsonl) результат другой. Например, «лимит подняли» и «лимит не стали поднимать» должны приводить к разным ответам. В обеих версиях пары Qwen справилась в 6 случаях с сервисом, в 7 с историей и в 7 с mem0. Посмотреть обе записи можно на вкладке «20 пар».

## Как проверить удаление

`python -m bench.delivery` перебирает все 720 порядков доставки шести сообщений. В 144 из них просьба забыть город поступает раньше первой записи о нём. Проверяем, что город не вернулся, а язык примеров и его источник сохранились. Полная проверка запускается командой `python -m unittest discover -s eval`.

<details>
<summary>Проверить результаты и повторить эксперимент</summary>


```bash
python eval/check_kt2.py
python eval/validate.py
python -m unittest discover -s eval
python -m bench.replay
python -m bench.dashboard
python -m bench.run --systems history service
```

`bench.replay` проверяет сохранённые ответы, `bench.dashboard` пересобирает страницу и таблицу по вопросам из тех же архивов. Последняя команда пишет новые трассы в `eval/runs/dev`. Для сравнения с mem0 и опыта с длинной историей нужны дополнительные зависимости.

```bash
python -m pip install -r requirements-comparison.txt
python -m bench.run --systems history mem0 service
python -m bench.run --systems history mem0 service --split stress
python -m bench.run --systems history mem0 service --split contrast --repeat 1
```

Для повторения генерации на Apple Silicon создайте отдельное окружение с MLX. Модель занимает около 840 МБ. Команда `bench.report` перезаписывает опубликованный снимок `results/`, выполняйте её в рабочей копии после обоих прогонов. Без MLX можно пересобрать только результаты правил командой `python -m bench.report`.

```bash
python3 -m venv .cache/agent
.cache/agent/bin/python -m pip install mlx-lm==0.32.2 mlx==0.33.0 transformers==5.27.1 huggingface-hub==2.8.0
HF_HOME=.cache/hf .cache/agent/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("mlx-community/Qwen2.5-1.5B-Instruct-4bit", revision="8b403126fc14f14cfc99bb4cfa72ecbc129ea677", allow_patterns=["*.json","*.safetensors","merges.txt","*.jinja"])'
HF_HOME=.cache/hf HF_HUB_OFFLINE=1 .cache/agent/bin/python -m bench.qwen --repeat 3
python -m bench.report --qwen
HF_HOME=.cache/hf HF_HUB_OFFLINE=1 .cache/agent/bin/python -m bench.qwen --split contrast --repeat 1
python -m bench.report --contrast
```

Если хранитель восстановит оригинальный `eval/.private/kt2-holdout-v1.zip`, отдельный запуск `python -m bench.run --systems history mem0 service --split heldout --unlock-kt4` проверит SHA-256 и оценит клиент на правилах. Содержимое и ответы закрытого набора в Git не попадают.

</details>

<details>
<summary>Вызвать сервис из своего приложения</summary>


Для доверенного локального процесса есть [Python API](memory/service.py) и JSONL. Этот пример запускается в bash после активации окружения.

```bash
python -m memory --db .cache/example.sqlite3 --tenant demo --subject ann --tree work <<'JSONL'
{"op":"create_tree","tenant_id":"demo","subject_id":"ann","tree_id":"work","operation_id":"c","name":"Работа"}
{"op":"ingest","tenant_id":"demo","subject_id":"ann","tree_id":"work","event_id":"a","occurred_at":"2026-12-01T10:00:00Z","text":"Порт сервиса — 9092."}
{"op":"query","tenant_id":"demo","subject_id":"ann","allowed_tree_ids":["work"],"text":"Какой порт сервиса?","now":"2026-12-01T11:00:00Z","token_budget":128}
JSONL
```

Организацию, владельца, деревья и канал задаёт вызывающая программа. Не выдавайте конечному пользователю доступ к файлу SQLite или параметрам запуска.

Для операции `forget` используйте прямую просьбу об одном свойстве, например «Забудь мой город» или «Не храни мой псевдоним». Вопрос, отрицание удаления или несколько целей требуют уточнения. При `needs_clarification` сведения сохраняются.

</details>
