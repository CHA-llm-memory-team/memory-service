# Память для агента

В проекте Atlas выбрали SQLite. Через час в протоколе утвердили PostgreSQL. Оба сообщения помещаются в запрос, но с полной историей Qwen называет SQLite. Если передать только протокол, модель отвечает правильно.

Сервис хранит в SQLite версии фактов и их источники. Клиент передаёт текст события, а при чтении получает актуальные сведения в пределах лимита. Поддерживаемые формулировки перечислены в [словаре](memory/language.py).

[Отчёт для защиты, 6 страниц](results/report.pdf) · [Техническое описание](design_doc.md) · [Архитектурные решения](adr/)

## Запуск

Откройте `results/dashboard.html` в браузере. Для живого демо понадобятся Python 3.11–3.13 и сеть при первой загрузке словаря токенов.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m memory.demo
```

В PowerShell используйте `py -3.13 -m venv .venv` и `.venv/Scripts/Activate.ps1`. Демо создаёт временную базу, удаляет город, открывает базу заново и проверяет, что язык примеров сохранился.

На 70 финальных вопросах Qwen дала 32 верных ответа с историей, 44 с mem0 и 60 с сервисом. С учётом 30 промежуточных вопросов получили 61, 74 и 90 из 100. Закрытые 30 историй недоступны.

Во вкладке «Отбор и формат» [сравнили три варианта](results/selection.json) на 75 вопросах с найденными фактами. История дала 61 верный ответ, выбранные сообщения в том же формате — 72, структурированные факты — 73. Доступны исходные ответы, включая регрессии.

Если лимит был 150 и его «не стали поднимать до 220», сервис оставляет 150 со ссылкой на прежнее решение. На вкладке «До и после» показаны [результаты](results/decisions.json) для обеих версий сервиса. На знакомых диалогах число полностью верных пар выросло с 6 до 17 из 20, на [дополнительных](eval/transfer.jsonl) — с 2 до 18 из 24. В каждой паре проверяются принятие и отклонение изменения. [План сравнения](eval/decisions.md) зафиксирован до реализации.

## Как проверить удаление

`python -m bench.delivery` перебирает все 720 порядков доставки шести сообщений. В 144 из них просьба забыть город поступает раньше первой записи о нём. Проверяем, что город не вернулся, а язык примеров и его источник сохранились. Полная проверка запускается командой `python -m unittest discover -s eval`.

<details>
<summary>Проверить результаты и повторить эксперимент</summary>


```bash
python eval/check_kt2.py
python eval/validate.py
python -m unittest discover -s eval
python -m bench.replay --verify-inputs
python -m bench.selection
python -m bench.dashboard
python -m bench.run --systems history service
```

`bench.replay --verify-inputs` проверяет сохранённые ответы и заново собирает контекст сервиса, `bench.dashboard` пересобирает страницу и таблицу по вопросам из тех же архивов. Последняя команда пишет новые трассы в `eval/runs/dev`. Для сравнения с mem0 и опыта с длинной историей нужны дополнительные зависимости.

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

Для сравнения решений достаточно базовых зависимостей и окружения MLX с моделью. Команды ниже создают только новый опыт и обновляют дашборд. Прежняя версия доступна как `extract_v1`, текущая — как `extract`. Данные исходного опыта с mem0 сохранены в `results/contrast.jsonl.gz`. Его можно воспроизвести на [версии до изменений](https://github.com/CHA-llm-memory-team/memory-service/tree/d29fcbd).

```bash
python -m bench.run --split decisions
HF_HOME=.cache/hf HF_HUB_OFFLINE=1 .cache/agent/bin/python -m bench.qwen --split decisions
python -m bench.report --decisions
```

Чтобы заново получить 75 контрольных ответов, нужны опубликованные трассы `results/dev.jsonl.gz`, окружение MLX и модель из инструкции выше. Флаг `--publish` заменит файлы опыта в `results/`. Без флагов `bench.selection` проверяет существующие результаты без вызова модели.

```bash
python -m bench.selection --prepare
HF_HOME=.cache/hf HF_HUB_OFFLINE=1 .cache/agent/bin/python -m bench.qwen --split selection
python -m bench.selection --publish
python -m bench.dashboard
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
