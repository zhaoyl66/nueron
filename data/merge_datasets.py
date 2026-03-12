"""
Merge all multi_choice_qa.json files into a single dataset.

Usage:
    python data/merge_datasets.py
"""

import json
from pathlib import Path

FILES = [
    "concepts_multi_choice_qa.json",
    "intention_multi_choice_qa.json",
    "tests_multi_choice_qa.json",
    "train_filtered_multi_choice_qa.json",
]

base = Path(__file__).parent
merged = {}

for fname in FILES:
    path = base / fname
    if not path.exists():
        print(f"[SKIP] {fname} not found")
        continue
    data = json.load(open(path, encoding="utf-8"))
    overlap = set(merged.keys()) & set(data.keys())
    if overlap:
        print(f"[WARN] {fname} has {len(overlap)} duplicate UUIDs, skipping duplicates")
    merged.update({k: v for k, v in data.items() if k not in merged})
    print(f"[OK]   {fname}: {len(data)} samples")

out_path = base / "all_multi_choice_qa.json"
json.dump(merged, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"\nMerged {len(merged)} samples → {out_path}")

# print breakdown by relation_name
from collections import Counter
counter = Counter(v["relation_name"] for v in merged.values())
print("\nBreakdown by relation_name:")
for name, count in sorted(counter.items()):
    print(f"  {name}: {count}")
