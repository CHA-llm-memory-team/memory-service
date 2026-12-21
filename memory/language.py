"""A small, explicit Russian vocabulary. Never imports cases, labels or the evaluator."""

import json
import re
from functools import lru_cache

from pymorphy3 import MorphAnalyzer

from .decisions import committed
from .policy import DATABASE, PERSONAL, TOPICS, forget_topics, matches, threat, topics

__all__ = [
    "PERSONAL",
    "TOPICS",
    "extract",
    "extract_v1",
    "forget_topics",
    "matches",
    "morph",
    "threat",
    "topics",
]


@lru_cache(maxsize=1)
def morph():
    return MorphAnalyzer()


def nominative(word):
    for parse in morph().parse(word):
        if "Geox" in parse.tag and ("loct" in parse.tag or "accs" in parse.tag):
            return "-".join(
                piece if piece in {"на", "над", "под"} else piece.capitalize()
                for piece in parse.normal_form.split("-")
            )
    return word


def city_name(name):
    adjective, space, city = name.partition(" ")
    if space:
        for parse in morph().parse(adjective):
            if "ADJF" in parse.tag:
                form = parse.inflect({"nomn"})
                if form:
                    return form.word.capitalize() + " " + nominative(city)
    return nominative(adjective)


CITY = re.compile(
    r"\b(?:(?P<negative>(?:больше )?не )?(?:живу в |переехал[аи]? в )|город\s*[-—:])"
    r"\s*(?P<name>[\w-]+(?: (?-i:[А-ЯЁA-Z])[\w-]+)?)",
    re.IGNORECASE,
)


def update_city(facts, text):
    for sentence in re.findall(r"[^.!?]+[.!?]?", text):
        if sentence.endswith("?") or re.search(r"\bесли\b", sentence, re.IGNORECASE):
            continue
        for match in CITY.finditer(sentence):
            if not match["negative"]:
                facts["город проживания"] = city_name(match["name"])
            elif match["negative"].casefold().startswith("больше"):
                facts["город проживания"] = None


# First capture is the value. None is a revocation. A single event may contain several facts.
RULES = [
    ("текущий работодатель", r"работаю в компании\s+([\w-]+)", str),
    ("любимая кухня", r"кухня\s*[-—:]\s*(\w+)", str),
    (
        "язык примеров",
        r"(?:примеры(?: кода)? на|любимый язык\s*[-—:])\s*([\w+#-]+)",
        str,
    ),
    ("длина ответа", r"(\w+)\s+ответы", str),
    ("использование эмодзи", r"(без|с)\s+эмодзи", lambda s: s.casefold() == "с"),
    ("офис", r"офис\s*[-—:]\s*([^.;]+)", str),
    ("страна размещения сервиса", r"размещаем .+? в ([\w-]+)", nominative),
    (
        "ответственный",
        r"ответственн(?:ый|ая)(?:(?: за [^—:;]+)?\s*[—:]\s*|\s+(?!за\b))([\w-]+)\s*(?:[.;]|$)",
        str,
    ),
    ("дата встречи", r"встреча\s*[-—:]?\s*(\d+ \w+)", str),
    ("окно обслуживания", r"окно обслуживания\s*[-—:]?\s*([^.;]+)", str),
    (
        "формат",
        r"(?:формат(?: обмена)?(?: проекта)?\s*[-—:]?|отчёт должен быть в)\s*([\w-]+)",
        str,
    ),
    ("язык интерфейса", r"(\w+) язык интерфейса", str),
    ("язык", r"язык проекта\s*[-—:]\s*([\w+#-]+)", str),
    (
        "хранилище",
        r"(?:используется|хранилище [\w-]+ заменено на|выбран)\s+(Redis|S3|MinIO|Memcached)\b",
        str,
    ),
    ("таймаут", r"таймаут[^.;\d]*(\d+)\s*сек", int),
    ("версия протокола", r"версия протокола\s*[-—:]\s*([\w.-]+?)(?:\.?$|\s)", str),
    ("подрядчик", r"подрядчик проекта\s*[-—:]\s*([\w-]+)", str),
    ("лимит", r"лимит\w* очереди\D*(\d+)", int),
    ("версия Java", r"Java\s+(\d+)", str),
    ("адрес сервера", r"адрес сервера\s*[-—:]\s*([\w.-]+?)\.?$", str),
    ("срок поставки", r"срок поставки\s*[-—:]\s*(\d+ \w+)", str),
    ("порт сервиса", r"порт сервиса\s*[-—:]\s*(\d+)", int),
    ("сервер", r"размещ[её]н на ([\w-]+)", str),
    ("псевдоним", r"псевдоним\s*[-—:]\s*([\w-]+)", str),
    ("напиток", r"напитков .+предпочитаю (\w+)", str),
    ("контакт", r"контакт для [^—:]+[—:]\s*([\w-]+)", str),
    ("название", r"название релиза\s*[-—:]\s*([\w-]+)", str),
    ("кабинет", r"кабинета\s*[-—:]\s*([\w-]+)", str),
    ("брокер", r"брокер(?: проекта)?\s*[-—:]?\s*([\w-]+)", str),
    ("стенд", r"стенд(?: проекта)?\s*[-—:]?\s*([\w-]+)", str),
]


def extract_v1(text, source):
    """Original message-level policy for the frozen reference clients."""
    text = text.strip()
    if re.search(
        r"возможно|обсуждаем|переход .+ отменён|не утвердили|не принято",
        text,
        re.IGNORECASE,
    ):
        return {}
    return _values(text, source)


def extract(text, source):
    text = text.strip()
    if text.startswith("{"):
        return _values(text, source)
    return committed(text, lambda clause: _values(clause, source), morph())


def _values(text, source):
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except ValueError:
            return {}
        db = obj.get("approved_database") if isinstance(obj, dict) else None
        return {"база проекта": db} if isinstance(db, str) and db.strip() else {}
    text = " ".join(text.split())
    facts = {}
    if source == "user":
        update_city(facts, text)
    for key, pattern, convert in RULES:
        found = re.search(pattern, text, re.IGNORECASE)
        if found:
            facts[key] = convert(found[1])
    for project, host in re.findall(
        r"проекта ([\w-]+) сервер ([\w-]+)", text, re.IGNORECASE
    ):
        facts["сервер " + project] = host
    # Prefer the last decision and ignore clauses describing a rejected alternative.
    approved = re.split(r",\s*а не\b", text, flags=re.IGNORECASE)[0]
    dbs = DATABASE.findall(approved)
    if dbs:
        facts["база проекта"] = dbs[-1]
    if re.search(r"не работаю", text, re.IGNORECASE):
        facts["текущий работодатель"] = None
    if re.search(r"подрядчик.+не выбран", text, re.IGNORECASE):
        facts["подрядчик"] = None
    return {k: v for k, v in facts.items() if source == "user" or k not in PERSONAL}
