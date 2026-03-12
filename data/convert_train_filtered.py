"""
Convert train_filtered.jsonl into the multi-choice QA format required by KeyNeuron.

Each item in train_filtered.jsonl has:
  - "input":  document review prompt (document text + checklist)
  - "output": JSON array of found issues, each with:
      "文件内容中存在问题原文内容": original text snippet containing the issue
      "存在问题": description of the issue
      "依据": legal/regulatory basis for identifying the issue

For each issue, a question is constructed:
    "关于以下原文内容：\n「{snippet}」\n以下哪项描述了该原文内容存在的问题？"
with 4 options (A/B/C/D): the correct "存在问题" + 3 distractors drawn from
other issues. Three shuffled variants are produced per question so that the
correct answer letter differs across variants.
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


def make_variants(question: str, correct: str, distractors: list[str]) -> tuple[list[str], list[str]]:
    pool = distractors[:3] + [correct]
    sentences, obj_labels = [], []
    for template in TEMPLATES:
        shuffled = pool[:]
        random.shuffle(shuffled)
        correct_letter = LETTERS[shuffled.index(correct)]
        options_str = "\n".join(f" {LETTERS[i]}. {opt}" for i, opt in enumerate(shuffled))
        prompt = template.format(question=question, options=options_str)
        sentences.append(prompt)
        obj_labels.append(correct_letter)
    return sentences, obj_labels


def load_issues(input_path: str) -> list[dict]:
    """Load all issues from train_filtered.jsonl."""
    issues = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            found = item.get("output", [])
            if isinstance(found, str):
                try:
                    found = json.loads(found)
                except (json.JSONDecodeError, TypeError):
                    continue
            if not isinstance(found, list):
                continue
            for issue in found:
                snippet = issue.get("文件内容中存在问题原文内容", "").strip()
                problem = issue.get("存在问题", "").strip()
                basis   = issue.get("依据", "").strip()
                if problem:
                    issues.append({
                        "snippet": snippet,
                        "problem": problem,
                        "basis":   basis,
                    })
    return issues


def convert(input_path: str, output_path: str) -> None:
    issues = load_issues(input_path)
    if not issues:
        print("No issues found — check the input file.")
        return

    all_problems = [iss["problem"] for iss in issues]
    result: dict = {}

    for iss in issues:
        correct  = iss["problem"]
        snippet  = iss["snippet"]
        basis    = iss["basis"]

        # distractors: other problem descriptions
        others = [p for p in all_problems if p != correct]
        distractors = random.sample(others, min(3, len(others)))
        while len(distractors) < 3:
            distractors.append(distractors[0])

        if snippet:
            question = (
                f"关于以下原文内容：\n「{snippet}」\n"
                f"以下哪项描述了该原文内容存在的问题？"
            )
        else:
            question = "以下哪项描述了文件中存在的问题？"

        sentences, obj_labels = make_variants(question, correct, distractors)

        entry_id = str(uuid.uuid1())
        result[entry_id] = {
            "sentences":     sentences,
            "obj_label":     obj_labels,
            "relation_name": basis if basis else "文件审查",
            "snippet":       snippet,   # traceability; ignored by KeyNeuron
        }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    print(f"Converted {len(result)} issues → {output_path}")


if __name__ == "__main__":
    base = Path(__file__).parent
    convert(
        input_path=str(base / "train_filtered.jsonl"),
        output_path=str(base / "train_filtered_multi_choice_qa.json"),
    )
