"""
Convert intention.json into the multi-choice QA format required by KeyNeuron.

Each item has a user_input and an intent_label. The question asks which label
best describes the user input. Correct answer = the item's intent_label;
three distractors are sampled from other items' labels (preferring same
intent_type to make the task non-trivial).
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


def make_variants(question: str, correct_label: str, distractors: list[str]) -> tuple[list[str], list[str]]:
    options_pool = distractors[:3] + [correct_label]
    sentences, obj_labels = [], []
    for template in TEMPLATES:
        shuffled = options_pool[:]
        random.shuffle(shuffled)
        correct_letter = LETTERS[shuffled.index(correct_label)]
        options_str = "\n".join(f" {LETTERS[i]}. {opt}" for i, opt in enumerate(shuffled))
        prompt = template.format(question=question, options=options_str)
        sentences.append(prompt)
        obj_labels.append(correct_letter)
    return sentences, obj_labels


def convert(input_path: str, output_path: str) -> None:
    items = json.load(open(input_path, encoding="utf-8"))

    # build distractor pool: prefer same intent_type (harder), then others
    all_labels = [item["intent_label"] for item in items]

    result: dict = {}
    for item in items:
        correct_label = item["intent_label"]
        intent_type   = item["intent_type"]
        user_input    = item["user_input"]

        same_type_labels  = [i["intent_label"] for i in items
                             if i["intent_label"] != correct_label and i["intent_type"] == intent_type]
        cross_type_labels = [i["intent_label"] for i in items
                             if i["intent_label"] != correct_label and i["intent_type"] != intent_type]

        pool = same_type_labels + cross_type_labels
        # deduplicate while preserving order
        seen, deduped = set(), []
        for lbl in pool:
            if lbl not in seen:
                seen.add(lbl)
                deduped.append(lbl)
        distractors = random.sample(deduped, min(3, len(deduped)))
        while len(distractors) < 3:
            distractors.append(distractors[0])

        question = f"以下哪个意图标签最准确地描述了该用户输入的意图？\n用户输入：「{user_input}」"
        sentences, obj_labels = make_variants(question, correct_label, distractors)

        entry_id = str(uuid.uuid1())
        result[entry_id] = {
            "sentences": sentences,
            "obj_label": obj_labels,
            "relation_name": intent_type,
            "original_id": item["id"],  # traceability; ignored by KeyNeuron
        }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    print(f"Converted {len(result)} intentions → {output_path}")


if __name__ == "__main__":
    base = Path(__file__).parent
    convert(
        input_path=str(base / "intention.json"),
        output_path=str(base / "intention_multi_choice_qa.json"),
    )
