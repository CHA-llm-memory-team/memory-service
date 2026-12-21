"""Example client. Leave non-answers to the service, even if an LLM is available."""


def respond(read, generate):
    """Call generate(context) only when the service has an answer."""
    status = read["status"]
    if status == "ok" and read["memory_context"] and not read["truncated"]:
        return generate(read["memory_context"])
    if status == "conflict":
        return "Источники расходятся. Какое значение верно?"
    if status == "needs_clarification":
        if "goal" in read:
            return "Уточните название объекта и что именно нужно найти."
        return "Уточните, что именно нужно удалить."
    if status == "budget_exhausted" or read["truncated"]:
        return "Ответ не помещается целиком. Уточните вопрос."
    return "Нет данных."
