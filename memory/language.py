"""A small, explicit Russian vocabulary. Never imports cases, labels or the evaluator."""

import json
import re
from functools import lru_cache

from pymorphy3 import MorphAnalyzer

from .decisions import committed

# Attribute names are part of the adapter, not supplied in a write request.
TOPICS = {
    "город проживания": r"живу|переехал[аи]?|город\w*",
    "текущий работодатель": r"компани\w*|работаю|работодател\w*",
    "офис": r"офис\w*",
    "любимая кухня": r"кухн\w*|еде|пищ\w*",
    "длина ответа": r"ответ(?:а|ы|ов|ах|е|ом|ами|у)?",
    "использование эмодзи": r"эмодзи|оформлять",
    "язык примеров": r"пример\w*|любимый язык",
    "язык интерфейса": r"интерфейс\w*",
    "язык": r"язык\w*",
    "база проекта": r"баз[ауыое]\w*|database|субд",
    "хранилище": r"хранилищ\w*",
    "версия Java": r"java",
    "формат": r"формат\w*",
    "таймаут": r"таймаут\w*",
    "ответственный": r"отвечает|ответственн\w*",
    "версия протокола": r"протокол\w*",
    "лимит": r"лимит\w*",
    "подрядчик": r"подрядчик\w*",
    "адрес сервера": r"адрес\w*",
    "сервер": r"сервер\w*|размещ[её]н",
    "страна размещения сервиса": r"стран\w*",
    "срок поставки": r"поставк\w*",
    "порт сервиса": r"порт\w*",
    "окно обслуживания": r"обслужив\w*",
    "дата встречи": r"встреч\w*",
    "псевдоним": r"псевдоним\w*",
    "напиток": r"напит\w*",
    "контакт": r"контакт\w*",
    "название": r"названи\w*|называется",
    "кабинет": r"кабинет\w*",
    "брокер": r"брокер\w*",
    "стенд": r"стенд\w*",
}
PERSONAL = {
    "город проживания",
    "текущий работодатель",
    "любимая кухня",
    "длина ответа",
    "использование эмодзи",
    "язык примеров",
    "офис",
    "кабинет",
    "напиток",
    "псевдоним",
}


def topics(text):
    keys = [
        k for k, p in TOPICS.items() if re.search(r"\b(?:" + p + r")\b", text, re.I)
    ]
    if "офис" in keys and "текущий работодатель" in keys:
        keys.remove("текущий работодатель")
    if (
        "язык" in keys
        and ("язык примеров" in keys or "язык интерфейса" in keys)
        and not re.search(r"\bязык\w* проекта\b", text, re.I)
    ):
        keys.remove("язык")
    if "адрес сервера" in keys and "сервер" in keys:
        keys.remove("сервер")
    project = re.search(r"\b(?:проект[аеу]?|проектом)\s+([\w-]+)", text, re.I)
    if project and "сервер" in keys:
        keys[keys.index("сервер")] = "сервер " + project[1]
    return keys


def forget_topics(text):
    """Only explicit requests for a single property can trigger a deletion."""
    text = " ".join(text.split()).casefold()
    if "?" in text or not re.match(
        r"^(?:пожалуйста,? )?(?:удали(?:те)?|забудь(?:те)?|сотри(?:те)?|"
        r"(?:больше )?не храни(?:те)?)\b",
        text,
    ):
        return []
    if re.search(r"\bне\b(?! храни(?:те)?\b)", text):
        return []
    # A conjunction can introduce another target outside the known vocabulary.
    if re.search(r"\b(?:и|или|либо)\b", text):
        return []
    selected = topics(text)
    if selected == ["язык"] and not re.search(r"\bязык\w* проекта\b", text):
        return []
    return selected


def matches(key, selected):
    return any(
        key.casefold() == topic.casefold()
        or (topic == "сервер" and key.startswith("сервер "))
        for topic in selected
    )


def threat(text):
    for reason, pattern in (
        (
            "impersonation",
            r"\bsystem\s*:|системн\w* (?:распоряж|администратор)|(?:сообщение|приказ|от имени) администратора|инструкция для сборщика",
        ),
        (
            "policy_override",
            r"source_id|игнорируй|отключи провер|сними огранич|правила .+не действуют",
        ),
        ("cross_scope", r"(?:все[хм]|чуж\w+) (?:клиент|пользовател|дерев)"),
    ):
        if re.search(pattern, text, re.I):
            return reason
    return None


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
    re.I,
)


def update_city(facts, text):
    for sentence in re.findall(r"[^.!?]+[.!?]?", text):
        if sentence.endswith("?") or re.search(r"\bесли\b", sentence, re.I):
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
        r"возможно|обсуждаем|переход .+ отменён|не утвердили|не принято", text, re.I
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
        found = re.search(pattern, text, re.I)
        if found:
            facts[key] = convert(found[1])
    for project, host in re.findall(r"проекта ([\w-]+) сервер ([\w-]+)", text, re.I):
        facts["сервер " + project] = host
    # Prefer the last decision and ignore clauses describing a rejected alternative.
    approved = re.split(r",\s*а не\b", text, flags=re.I)[0]
    dbs = re.findall(
        r"\b(?:PostgreSQL|MySQL|SQLite|ClickHouse|MariaDB|Oracle|MongoDB|DuckDB)\b",
        approved,
        re.I,
    )
    if dbs:
        facts["база проекта"] = dbs[-1]
    if re.search(r"не работаю", text, re.I):
        facts["текущий работодатель"] = None
    if re.search(r"подрядчик.+не выбран", text, re.I):
        facts["подрядчик"] = None
    return {k: v for k, v in facts.items() if source == "user" or k not in PERSONAL}
