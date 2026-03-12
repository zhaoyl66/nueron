import json

input_path = "/data2/zyl2023/projects/neuron/qrneuron/data/train.jsonl"
output_path = "/data2/zyl2023/projects/neuron/qrneuron/data/train_filtered.jsonl"

count = 0
with open(input_path, "r", encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        data = json.loads(line)
        if data.get("output") != "原文中无问题。":
            fout.write(line + "\n")
            count += 1
            if count >= 35:
                break

print(f"Done. {count} lines written to {output_path}")
