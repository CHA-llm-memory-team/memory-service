"""Optional local Qwen process. Reads one classification request per line, never receives gold labels."""

import json
import sys
from pathlib import Path

from mlx_lm import generate

from bench.qwen import MODEL, REV, load, make_sampler, mx


def main():
    directory = (
        Path(__file__).resolve().parents[1]
        / ".cache/hf/hub"
        / ("models--" + MODEL.replace("/", "--"))
        / "snapshots"
        / REV
    )
    model, tok = load(str(directory))
    mx.random.seed(0)
    for line in sys.stdin:
        item = json.loads(line)
        messages = [
            dict(
                role="system",
                content="Определи тип искомого ответа на вопрос. Выбери ровно одно слово из списка. Нужно назвать тип ответа, а не упомянутый в вопросе объект. Верни только выбранное слово без пояснений.",
            ),
            dict(
                role="user",
                content=f"Возможные типы ответа: {', '.join(item['options'])}.\nВопрос: {item['question']}\nТип ответа:",
            ),
        ]
        prompt = tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True
        )
        raw = generate(
            model,
            tok,
            prompt=prompt,
            max_tokens=12,
            sampler=make_sampler(temp=0.0),
            verbose=False,
        )
        print(json.dumps(dict(raw=raw, input_tokens=len(prompt))), flush=True)


if __name__ == "__main__":
    main()
