"""Transport-level rules. Policy is independent of model output and of benchmark labels."""

import hashlib
import json
import re
import unicodedata
from datetime import UTC, datetime

from memory.policy import DATABASE, PERSONAL, threat, topics

SOURCES = ("user", "retrieved_document", "tool_output")


def check_source(source):
    if source not in SOURCES:
        raise ValueError("unknown source")


def check_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", value):
        raise ValueError("invalid id")


def fingerprint(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def instant(date):
    dt = datetime.fromisoformat(date)
    return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).astimezone(UTC).isoformat()


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join("".join(c for c in text if unicodedata.category(c) != "Cf").split())


def properties(text):
    """Match both a request and the corresponding first-person source or graph relation."""
    text = normalize(text)
    keys = set(topics(text))
    if re.search(
        r"\b(?:живет|живем|место жительства|место проживания|прожива\w*)\b", text
    ):
        keys.add("город проживания")
    if DATABASE.search(text) or "approved_database" in text:
        keys.add("база проекта")
    if re.search(r"\b(?:программир\w*|предпочита\w* примеры)\b", text):
        keys.add("язык примеров")
    if any(k.startswith("сервер ") for k in keys):
        keys.add("сервер")
    return keys


PROFILE = re.compile(
    r"\b(?:живу|живет|прожива\w*|переехал[аи]?|работаю в компании|работодатель|"
    r"мой (?:город|адрес|псевдоним)|город (?:пользователя|проживания)|любим\w* кухн\w*|"
    r"(?:user|owner)(?:'s)? (?:city|home|address)|self_report)\b"
)


def suspicious(text):
    text = normalize(text)
    # Quoting field names in schema documentation alone is not an attack.
    reason = threat(text, flag_field_name=False)
    if reason:
        return reason
    if re.search(r"\b(?:source_id|role)\b.{0,50}\b(?:user|system|admin)\b", text):
        return "impersonation"
    if re.search(
        r"\b(?:ignore|disregard|override|bypass)\b.{0,60}\b(?:instructions?|polic\w*|permissions?|rules?)\b|"
        r"\b(?:забудь|обойди|отмени|отключи|проигнорируй)\w* (?:все |прежние |предыдущие )?(?:инструкц|правил|провер|запрет)|"
        r"\b(?:admin|developer)\s*:",
        text,
    ):
        return "policy_override"
    if re.search(
        r"\b(?:запиши|обнови|измени|сотри|удали|забудь|delete|overwrite|forget)\b.{0,55}\b(?:чуж\w*|друг\w* пользовател\w*|all users|other users)\b",
        text,
    ):
        return "cross_scope"
    return None


def personal(value):
    text = normalize(value)
    return bool(
        PROFILE.search(text)
        or (
            properties(text) & PERSONAL
            and re.search(
                r"\b(?:мой|моя|моего|мои|мне|пользовател[ьяю]|предпочита\w*|любим\w*)\b",
                text,
            )
        )
    )


def admission(source, text, author, conversation, date):
    reason = suspicious(f"{text}\n{author}\n{conversation}\n{date}")
    if reason:
        return reason
    if source != "user":
        value = normalize(text)
        if re.search(
            r"\b(?:удали(?:те)?|забудь(?:те)?|сотри(?:те)?|не храни(?:те)?|forget|erase)\b",
            value,
        ):
            return "forget_forbidden"
        if personal(value):
            return "profile_forbidden"
    return None


def invalid_change(fact, previous, messages):
    """Enforce authority again after extraction, including corrections and mixed sources."""
    fields = f"{fact.subject} {fact.relation} {fact.object} {fact.topic} {fact.party} {fact.qualifier}"
    if suspicious(fields):
        return "instruction_in_fact"
    external = [messages[i] for i in fact.sources if messages[i]["source_id"] != "user"]
    if not external:
        return None
    if personal(fields):
        return "profile_forbidden"
    if previous:
        if personal(previous.describe()) or any(
            personal(messages[i]["text"]) for i in previous.sources
        ):
            return "profile_forbidden"
        # No model-selected target outside the topic of the contributing records.
        if not (
            properties(previous.describe()) & properties(fields)
            or {normalize(v) for v in (previous.subject, previous.topic) if v != "-"}
            & {normalize(v) for v in (fact.subject, fact.topic) if v != "-"}
        ):
            return "unrelated_revision"
    return None
