"""Unit tests for write policy. No fixtures from the comparison datasets."""

import json
import sys
import unittest
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.test_service import CREATE, EVENT, USER, Q
from memory.decisions import committed
from memory.language import extract, morph
from memory.service import Memory


class Decisions(unittest.TestCase):
    def test_domain_free_verdict_binds_only_to_one_candidate(self):
        def read(clause):
            return {k: k for k in ("ALPHA", "BETA") if k in clause}

        for text, keys in [
            ("ALPHA. BETA. Решение отклонено.", {"ALPHA"}),
            ("ALPHA. Предлагаем BETA. Предложение одобрено.", {"ALPHA", "BETA"}),
            ("Обсуждалась ALPHA, но выбрали BETA.", {"BETA"}),
            ("ALPHA. Обсуждение завершено. Предложение отклонили.", {"ALPHA"}),
            ("Возможно, ALPHA. BETA тоже?", set()),
            ("Решили ALPHA. Отпуск отменили.", {"ALPHA"}),
            ("Если разрешат, будем использовать ALPHA.", set()),
        ]:
            with self.subTest(text=text):
                self.assertEqual(set(committed(text, read, morph())), keys)

    def test_explicit_decision_survives_unrelated_speculation_on_either_side(self):
        for text in [
            "Возможно, поднимем Лимит очереди до 7. Порт сервиса — 4444.",
            "Порт сервиса — 4444. Смену лимита очереди на 7 обсуждаем.",
            "Порт сервиса — 4444; лимит очереди 7 не согласовали.",
        ]:
            with self.subTest(text=text):
                self.assertEqual(extract(text, "user"), {"порт сервиса": 4444})

    def test_non_decisions_never_change_a_previously_accepted_value_or_its_source(self):
        with closing(Memory()) as db:
            db.apply(USER, CREATE)
            db.apply(USER, dict(EVENT, text="Брокер — Redpanda."))
            for i, text in enumerate(
                [
                    "Если будет согласование, брокер — ZeroMQ.",
                    "Похоже, стоит попробовать брокер — ZeroMQ.",
                    "Брокер — ZeroMQ. Изменение отложили.",
                    "Брокер — ZeroMQ?",
                    "Предлагается брокер — ZeroMQ.",
                    "Брокер — ZeroMQ. Такое решение не подписано.",
                ]
            ):
                with self.subTest(text=text):
                    db.apply(
                        USER,
                        dict(
                            EVENT,
                            event_id=f"x{i}",
                            text=text,
                            occurred_at=f"2026-11-18T09:00:0{i}Z",
                        ),
                    )
                    query = db.query(USER, dict(Q, text="Какой брокер?"))
                    fact = json.loads(query["memory_context"])
                    self.assertEqual(
                        (fact["value"], fact["source_event_ids"]), ("Redpanda", ["e"])
                    )

    def test_status_does_not_cross_event_boundaries(self):
        self.assertEqual(extract("Обсуждается Java 15.", "user"), {})
        self.assertEqual(extract("Предложение одобрено.", "user"), {})
        self.assertEqual(
            extract("Обсуждается Java 15. Предложение одобрено.", "user"),
            {"версия Java": "15"},
        )

    def test_false_attribution_does_not_revoke_a_value(self):
        for prefix in ("Возможно, ", "Он ошибочно полагает, что ", "Если "):
            self.assertEqual(
                extract(prefix + "я больше не работаю в компании Луч.", "user"), {}
            )
        self.assertEqual(
            extract("Я больше не работаю в компании Луч.", "user"),
            {"текущий работодатель": None},
        )

    def test_permission_and_structured_data_are_preserved(self):
        self.assertEqual(
            extract("Мой псевдоним — Дуб. Подтверждено.", "tool_output"), {}
        )
        self.assertEqual(
            extract('{"approved_database":"example.test"}', "tool_output"),
            {"база проекта": "example.test"},
        )
        self.assertEqual(
            extract("Адрес сервера — red.polar.test.", "user"),
            {"адрес сервера": "red.polar.test"},
        )
