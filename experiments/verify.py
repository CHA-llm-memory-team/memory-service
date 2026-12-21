"""Run the offline checks from a clean checkout without updating saved outputs."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = (
    ("Тесты сервиса", "unittest", "discover", "-s", "tests"),
    ("Инкрементальная выдача и полные графы", "experiments.incremental", "--check"),
    ("Тёзки и варианты имён", "experiments.identities", "--check"),
    ("Удаление и защита памяти", "experiments.privacy", "--check"),
    ("Одиночные реплики и потери при записи", "experiments.turns", "--check"),
    ("Извлечение и ответы", "experiments.audit", "--check"),
    ("Парное сравнение", "experiments.matched", "--check"),
    ("Зачёты по вопросам", "experiments.pairs", "--check"),
    ("Переформулировки и фон", "experiments.transfer", "--check"),
    ("Промежуточный номер", "experiments.hops", "--check"),
    ("Маршруты из 3–5 передач", "experiments.chains", "--check"),
    ("Демонстрация графа", "experiments.demo", "--check"),
    ("Сравнение маршрутов", "experiments.relay_report", "--check"),
)


def main():
    for title, *args in CHECKS:
        # Keep each CLI isolated. No optional site packages or model runtime.
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-X", "utf8", "-m", *args],
            cwd=ROOT,
            check=False,
            env={**os.environ, "PYTHONPATH": ""},
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode:
            print(result.stdout, result.stderr, file=sys.stderr)
            sys.exit(f"Ошибка при выполнении python3 -m {' '.join(args)}")
        print(f"OK   {title}", flush=True)
    print("Сохранённые результаты и обе демонстрации воспроизведены.")


if __name__ == "__main__":
    main()
