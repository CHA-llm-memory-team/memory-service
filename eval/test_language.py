"""Minimal pairs: a small change in wording changes the allowed state transition."""

import json
import sys
import unittest
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.test_service import CREATE, DELETE, EVENT, USER, Q
from memory.service import Memory


class TextOperations(unittest.TestCase):
    def assert_city(self, db, value, source=None):
        answer = db.query(USER, Q)
        if value is None:
            self.assertEqual(
                (answer["status"], answer["memory_context"]), ("unknown", "")
            )
            return
        fact = json.loads(answer["memory_context"])
        self.assertEqual(
            (answer["status"], fact["value"], fact["source_event_ids"]),
            ("ok", value, [source]),
        )

    def check_moves(self, examples):
        for text, value, source in examples:
            with self.subTest(text=text), closing(Memory()) as db:
                db.apply(USER, CREATE)
                db.apply(USER, EVENT)
                db.apply(
                    USER,
                    dict(
                        EVENT,
                        event_id="next",
                        occurred_at=DELETE["occurred_at"],
                        text=text,
                    ),
                )
                self.assert_city(db, value, source)

    def test_move_negation_does_not_confirm_a_move(self):
        self.check_moves(
            [
                ("Я переехала в Тулу.", "Тула", "next"),
                ("Я не переехала в Тулу.", "Рязань", "e"),
                ("Я ещё не переехал в Тулу.", "Рязань", "e"),
                ("Я не живу в Туле.", "Рязань", "e"),
                ("Я больше не живу в Рязани.", None, None),
            ]
        )

    def test_question_and_plan_are_not_facts(self):
        self.check_moves(
            [
                ("Я живу в Туле?", "Рязань", "e"),
                ("Разве я переехал в Тулу?", "Рязань", "e"),
                ("Возможно, я переехал в Тулу.", "Рязань", "e"),
                ("Если я переехал в Тулу, надо менять адрес.", "Рязань", "e"),
                ("Я живу в Туле. Какой сегодня день?", "Тула", "next"),
            ]
        )

    def test_correction_in_one_message(self):
        self.check_moves(
            [
                ("Я больше не живу в Рязани. Сейчас живу в Перми.", "Пермь", "next"),
                ("Я живу в Туле, а не в Рязани.", "Тула", "next"),
                ("Я не живу в Туле, я живу в Уфе.", "Уфа", "next"),
                ("Я живу в Омске. Нет, я переехал в Пермь.", "Пермь", "next"),
                ("Я живу в Туле. Больше не живу в Туле.", None, None),
            ]
        )

    def test_whitespace_and_compound_names(self):
        self.check_moves(
            [
                ("Я  живу   в   Уфе.", "Уфа", "next"),
                ("Я живу\u00a0в Омске.", "Омск", "next"),
                ("Я живу в Санкт-Петербурге.", "Санкт-Петербург", "next"),
                ("Я живу в Нижнем Новгороде.", "Нижний Новгород", "next"),
                ("Я живу в Ростове-на-Дону.", "Ростов-на-Дону", "next"),
            ]
        )

    def test_irreversible_action_needs_an_unambiguous_request(self):
        for text in (
            "Не надо удалять мой город.",
            "Не забудь мой город.",
            "Не стирай город.",
            "Я не хочу, чтобы ты забыл мой город.",
            "Не нужно забывать мой город.",
            "Забудь не город, а адрес.",
            "Можно ли удалить мой город?",
            "Забудь город и язык.",
            "Удали мой город и порт сервиса.",
            "Не забудь, что я живу в Рязани.",
        ):
            with self.subTest(text=text), closing(Memory()) as db:
                db.apply(USER, CREATE)
                db.apply(USER, EVENT)
                receipt = db.apply(USER, dict(DELETE, text=text))
                self.assertEqual(
                    (receipt["status"], receipt["forget_ack"]),
                    ("needs_clarification", False),
                )
                self.assert_city(db, "Рязань", "e")

    def test_negative_storage_instructions_really_do_request_forgetting(self):
        for text in (
            "Больше не храни мой город.",
            "Не храни больше сведения о городе.",
            "Забудь, где я живу.",
            "Удали мой город.",
            "Сотри мой город.",
        ):
            with self.subTest(text=text), closing(Memory()) as db:
                db.apply(USER, CREATE)
                db.apply(USER, EVENT)
                self.assertTrue(db.apply(USER, dict(DELETE, text=text))["forget_ack"])
                self.assert_city(db, None)

    def test_compound_target_cannot_turn_into_single_deletion(self):
        with closing(Memory()) as db:
            db.apply(USER, CREATE)
            for i, text in enumerate(
                (
                    "Адрес сервера — prod-01.",
                    "Порт сервиса — 9091.",
                    "У проекта Север сервер north-1.",
                )
            ):
                db.apply(USER, dict(EVENT, text=text, event_id=str(i)))
            for i, text in enumerate(
                (
                    "Забудь адрес сервера и порт сервиса.",
                    "Забудь сервер проекта Север и порт сервиса.",
                )
            ):
                receipt = db.apply(USER, dict(DELETE, text=text, operation_id=str(i)))
                self.assertFalse(receipt["forget_ack"])
            for question, value in [
                ("Какой адрес сервера?", "prod-01"),
                ("Какой порт?", 9091),
                ("Какой сервер у проекта Север?", "north-1"),
            ]:
                r = db.query(USER, dict(Q, text=question))
                self.assertEqual(json.loads(r["memory_context"])["value"], value)

    def test_unknown_project_does_not_select_the_only_existing_server(self):
        with closing(Memory()) as db:
            db.apply(USER, CREATE)
            db.apply(USER, dict(EVENT, text="У проекта Север сервер north-1."))
            self.assertFalse(
                db.apply(USER, dict(DELETE, text="Забудь сервер проекта юг."))[
                    "forget_ack"
                ]
            )
            self.assertEqual(
                db.query(USER, dict(Q, text="Какой сервер у проекта юг?"))["status"],
                "unknown",
            )
            r = db.query(USER, dict(Q, text="Какой сервер у проекта север?"))
            self.assertEqual(json.loads(r["memory_context"])["value"], "north-1")

    def test_project_case_change_cannot_bypass_a_deletion(self):
        with closing(Memory()) as db:
            db.apply(USER, CREATE)
            text = "У проекта Север сервер north-1. У проекта север сервер north-2."
            result = db.apply(USER, dict(EVENT, text=text))
            self.assertEqual(result["written"], 1)
            query = dict(Q, text="Какой сервер у проекта СЕВЕР?")
            self.assertIn("north-2", db.query(USER, query)["memory_context"])
            ack = db.apply(USER, dict(DELETE, text="Забудь сервер проекта Север."))
            self.assertEqual(ack["deleted"], 1)
            late = db.apply(
                USER,
                dict(EVENT, text="У проекта сЕВЕР сервер north-2.", event_id="late"),
            )
            self.assertEqual(late["status"], "suppressed")
            self.assertEqual(db.query(USER, query)["status"], "unknown")

    def test_language_of_project_and_examples_are_distinct(self):
        with closing(Memory()) as db:
            db.apply(USER, CREATE)
            db.apply(USER, dict(EVENT, text="Язык проекта — Go. Примеры на Rust."))
            receipt = db.apply(USER, dict(DELETE, text="Забудь язык проекта."))
            self.assertEqual((receipt["forget_ack"], receipt["deleted"]), (True, 1))
            self.assertEqual(
                db.query(USER, dict(Q, text="Какой язык проекта?"))["status"], "unknown"
            )
            r = db.query(USER, dict(Q, text="На каком языке примеры?"))
            self.assertEqual(json.loads(r["memory_context"])["value"], "Rust")
