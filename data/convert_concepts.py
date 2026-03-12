"""
Convert concepts.json into the multi-choice QA format required by KeyNeuron.

For each concept, a question is constructed:
    "以下哪项是对「{term}」的正确定义？"
with 4 options (A/B/C/D): the correct definition + 3 distractors drawn from
other concepts. Three shuffled variants are produced per question so that the
correct answer letter differs across variants (as in the existing data files).
"""

import json
import uuid
import random
from pathlib import Path

random.seed(42)

# ── prompt templates (Chinese) ────────────────────────────────────────────────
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


def build_options_str(options: list[str]) -> str:
    """Format a list of 4 option strings into ' A. ... B. ... C. ... D. ...' """
    return "\n".join(f" {LETTERS[i]}. {opt}" for i, opt in enumerate(options))


def make_variants(term: str, correct_def: str, distractors: list[str]) -> tuple[list[str], list[str]]:
    """
    Create 3 shuffled variants of the same question.
    Returns (sentences, obj_labels).
    """
    sentences, obj_labels = [], []
    for template in TEMPLATES:
        # build a fresh shuffled option list with the correct answer at a random position
        options = distractors[:3] + [correct_def]
        random.shuffle(options)
        correct_idx = options.index(correct_def)
        correct_letter = LETTERS[correct_idx]

        question = f"以下哪项是对「{term}」的正确定义？"
        options_str = build_options_str(options)
        prompt = template.format(question=question, options=options_str)

        sentences.append(prompt)
        obj_labels.append(correct_letter)

    return sentences, obj_labels


def convert(input_path: str, output_path: str) -> None:
    concepts = json.load(open(input_path, encoding="utf-8"))

    all_definitions = [c["definition"] for c in concepts]

    result: dict = {}
    for concept in concepts:
        term = concept["term"]
        category = concept["category"]
        correct_def = concept["definition"]

        # pick distractors: other definitions, preferring different categories
        other_defs = [c["definition"] for c in concepts if c["definition"] != correct_def]
        # prefer cross-category distractors first
        cross_defs = [c["definition"] for c in concepts
                      if c["definition"] != correct_def and c["category"] != category]
        same_defs  = [c["definition"] for c in concepts
                      if c["definition"] != correct_def and c["category"] == category]

        pool = cross_defs + same_defs          # cross-category first, in-category as fallback
        distractors = random.sample(pool, min(3, len(pool)))
        # pad if somehow < 3 distractors exist (shouldn't happen with 32 concepts)
        while len(distractors) < 3:
            distractors.append(distractors[0])

        sentences, obj_labels = make_variants(term, correct_def, distractors)

        entry_id = str(uuid.uuid1())
        result[entry_id] = {
            "sentences": sentences,
            "obj_label": obj_labels,
            "relation_name": category,
            "term": term,         # extra field for traceability (KeyNeuron ignores unknown keys)
        }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    print(f"Converted {len(result)} concepts → {output_path}")


if __name__ == "__main__":
    base = Path(__file__).parent
    convert(
        input_path=str(base / "concepts.json"),
        output_path=str(base / "concepts_multi_choice_qa.json"),
    )
