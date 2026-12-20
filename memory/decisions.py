"""Decide whether an extracted assertion can change memory, before any write.

The classifier knows grammatical markers, not field names or possible values.
A verdict can qualify one adjacent clause in this message, never a prior event.
"""

import re
from enum import Enum, auto


class Stance(Enum):
    ASSERTED = auto()
    PROPOSED = auto()
    CONFIRMED = auto()
    DENIED = auto()
    NEGATED = auto()


# Lemmas, not sentence templates. Keep the categories separate: a proposal
# can be confirmed, but a question or a false attribution isn't an assertion.
REJECT = frozenset(
    "отменить отменять отклонить отвергнуть отказаться отказать передумать "
    "опровергнуть аннулировать отозвать запретить отложить отмена отказ "
    "ошибка ошибочно ошибочный опечатка неверно неверный".split()
)
PROPOSE = frozenset(
    "предложить предлагать предлагаться предложение обсуждать обсуждаться "
    "рассматривать рассматриваться хотеть хотеться мочь собираться намереваться "
    "планировать планироваться план идея проектировать предварительный "
    "черновик черновой гипотеза предполагать предполагаться возможно вероятно "
    "если бы якобы допустим предположить пожелание рекомендовать можно "
    "стоить намерение сомневаться".split()
)
CONFIRM = frozenset(
    "утвердить принять одобрить согласовать подтвердить подписать решить "
    "договориться ввести установить запустить завершить внедрить выбрать "
    "постановить".split()
)
REFERENCE = frozenset(
    "это он она они оно решение изменение предложение вариант заявка "
    "замена переход правка поправка договорённость инициатива перенос".split()
)

# Preserve punctuation inside identifiers, decimal numbers and network addresses.
BOUNDARY = re.compile(
    r"(?<=[.!?])\s+|[;\n]+|,\s+(?:но|однако|зато|а(?!\s+не\b))\s+",
    re.I,
)
NEGATION = re.compile(r"\bне\b(?!\s+(?:только|позже|раньше|менее|более)\b)", re.I)


def clauses(text):
    for fragment in BOUNDARY.split(text):
        # A repeated subject can restart an independent assertion. Keep
        # subordinate and conditional clauses attached to their predicate.
        if not re.search(r"\b(?:если|что|когда|чтобы)\b", fragment, re.I):
            repeated = re.match(
                r"^\s*(я|мы|он|она|они)\s+.+?,\s+(?=\1\s)", fragment, re.I
            )
            if repeated:
                yield repeated[0].rstrip(", ")
                fragment = fragment[repeated.end() :]
        if fragment.strip():
            yield fragment.strip()


def classify(clause, analyzer):
    """Return stance and whether it could qualify a preceding candidate."""
    if "?" in clause:
        return Stance.DENIED, False
    # In 'X, а не Y' the rejection concerns the alternative.
    main = re.split(r",\s*а не\b", clause, maxsplit=1, flags=re.I)[0]
    words = re.findall(r"[а-яё]+", main.casefold())
    parsed = [analyzer.parse(word)[0] for word in words]
    lemmas = {p.normal_form for p in parsed}
    has_ref = bool(lemmas & REFERENCE)
    standalone = not any(p.tag.POS == "NOUN" for p in parsed)
    related = has_ref or (standalone and bool(lemmas & (REJECT | CONFIRM)))
    if lemmas & REJECT:
        return Stance.DENIED, related
    conditional = (
        "если" in lemmas or "бы" in lemmas or any("futr" in p.tag for p in parsed)
    )
    if NEGATION.search(main):
        if conditional or lemmas & PROPOSE:
            return Stance.DENIED, related
        return Stance.NEGATED, related
    if conditional or (lemmas & PROPOSE - {"предложение", "план"}):
        return Stance.PROPOSED, has_ref
    if lemmas & CONFIRM:
        return Stance.CONFIRMED, has_ref or standalone
    if lemmas & PROPOSE:
        return Stance.PROPOSED, has_ref
    return Stance.ASSERTED, False


def committed(text, parse, analyzer):
    """Hold one candidate until we know the verdict of the next clause."""
    facts = {}
    pending = None
    for clause in clauses(text):
        candidate = parse(clause)
        if not candidate and not pending:
            continue
        state, related = classify(clause, analyzer)
        if pending is not None:
            previous, prior = pending
            if related and not candidate:
                if state in (Stance.DENIED, Stance.NEGATED, Stance.PROPOSED):
                    prior = state
                elif state == Stance.CONFIRMED and prior == Stance.PROPOSED:
                    prior = state
            if prior in (Stance.ASSERTED, Stance.CONFIRMED):
                facts.update(previous)
        pending = None
        if not candidate:
            continue
        # A revocation is an actual state transition. Do not treat "no longer"
        # as a rejected proposal or turn a question into a revocation.
        if state == Stance.NEGATED:
            candidate = {k: v for k, v in candidate.items() if v is None}
            state = Stance.ASSERTED
        if candidate:
            pending = candidate, state
    if pending and pending[1] in (Stance.ASSERTED, Stance.CONFIRMED):
        facts.update(pending[0])
    return facts
