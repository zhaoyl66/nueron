"""
Convert 00tests.json into the multi-choice QA format required by KeyNeuron.

Each item already has structured options (A/B/C/D) and a correct answer.
Three variants are produced per question by shuffling the option order so that
the correct answer letter differs across variants.
"""

import json
import uuid
import random
from pathlib import Path

random.seed(42)

TEMPLATES = [
    (
        "你将被要求回答一道选择题。请用对应正确答案的字母作答，后面跟一个句号。"
        "无需提供解释，所以你的回答应该很简短。\n"
        "现在请回答这道题：\n"
        "{question}\n{options}\n\n回答："
    ),
    (
        "下面是一道选择题。请用最能回答问题的字母作答。"
        "保持简洁，只写对应答案的字母，后面跟一个句号，不需要解释。\n"
        "题目是：\n"
        "{question}\n{options}\n\n回答："
    ),
    (
        "请准备好回答一道选择题。请提供对应正确答案的字母，后面跟一个句号。"
        "保持简洁；无需解释。\n"
        "题目是：\n"
        "{question}\n{options}\n\n你的回答："
    ),
]

LETTERS = ["A", "B", "C", "D"]


def make_variants(question: str, options: dict, correct_letter: str) -> tuple[list[str], list[str]]:
    """
    Create 3 shuffled variants. `options` is a dict {letter: text}.
    Returns (sentences, obj_labels).
    """
    correct_text = options[correct_letter]
    option_texts = list(options.values())

    sentences, obj_labels = [], []
    for template in TEMPLATES:
        shuffled = option_texts[:]
        random.shuffle(shuffled)
        new_correct_letter = LETTERS[shuffled.index(correct_text)]
        options_str = "\n".join(f" {LETTERS[i]}. {text}" for i, text in enumerate(shuffled))
        prompt = template.format(question=question, options=options_str)
        sentences.append(prompt)
        obj_labels.append(new_correct_letter)

    return sentences, obj_labels


def convert(input_path: str, output_path: str) -> None:
    items = json.load(open(input_path, encoding="utf-8"))

    result: dict = {}
    for item in items:
        sentences, obj_labels = make_variants(
            question=item["question"],
            options=item["options"],
            correct_letter=item["answer"],
        )
        entry_id = str(uuid.uuid1())
        result[entry_id] = {
            "sentences": sentences,
            "obj_label": obj_labels,
            "relation_name": item.get("type", "单项选择题"),
            "original_id": item["id"],   # traceability; ignored by KeyNeuron
        }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    print(f"Converted {len(result)} questions → {output_path}")


if __name__ == "__main__":
    base = Path(__file__).parent
    convert(
        input_path=str(base / "00tests.json"),
        output_path=str(base / "tests_multi_choice_qa.json"),
    )
