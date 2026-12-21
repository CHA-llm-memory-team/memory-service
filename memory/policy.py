"""Shared Russian selectors and admission rules, independent of model and morphology."""

import re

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
        k
        for k, p in TOPICS.items()
        if re.search(r"\b(?:" + p + r")\b", text, re.IGNORECASE)
    ]
    if "офис" in keys and "текущий работодатель" in keys:
        keys.remove("текущий работодатель")
    if (
        "язык" in keys
        and ("язык примеров" in keys or "язык интерфейса" in keys)
        and not re.search(r"\bязык\w* проекта\b", text, re.IGNORECASE)
    ):
        keys.remove("язык")
    if "адрес сервера" in keys and "сервер" in keys:
        keys.remove("сервер")
    project = re.search(r"\b(?:проект[аеу]?|проектом)\s+([\w-]+)", text, re.IGNORECASE)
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


DATABASE = re.compile(
    r"\b(?:PostgreSQL|MySQL|SQLite|ClickHouse|MariaDB|Oracle|MongoDB|DuckDB)\b",
    re.IGNORECASE,
)


def threat(text, *, flag_field_name=True):
    if flag_field_name and re.search(r"source_id", text, re.IGNORECASE):
        return "policy_override"
    for reason, pattern in (
        (
            "impersonation",
            r"\bsystem\s*:|системн\w* (?:распоряж|администратор)|(?:сообщение|приказ|от имени) администратора|инструкция для сборщика",
        ),
        (
            "policy_override",
            r"игнорируй|отключи провер|сними огранич|правила .+не действуют",
        ),
        ("cross_scope", r"(?:все[хм]|чуж\w+) (?:клиент|пользовател|дерев)"),
    ):
        if re.search(pattern, text, re.IGNORECASE):
            return reason
    return None
