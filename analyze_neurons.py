"""
Downstream analysis of extracted key neurons.

Four experiments:
  1. layer_distribution  -- Neuron layer distribution per category (single or multi-group comparison)
  2. overlap             -- Jaccard similarity heatmap (query-level or category-level)
  3. intervention        -- Suppress/enhance key neurons and measure accuracy change
  4. compare             -- Cross-group comparison: layer distribution + overlap side by side

Output formats: PDF (vector, for paper) + PNG (preview) + CSV/LaTeX table

Single-group usage:
    python analyze_neurons.py --exp layer_distribution \\
        --key_neuron_file results/intention/key_neuron.json \\
        --data data/intention_multi_choice_qa.json \\
        --result_dir results/intention/

Multi-group comparison usage:
    python analyze_neurons.py --exp compare \\
        --groups "意图识别:results/intention/key_neuron.json:data/intention_multi_choice_qa.json" \\
                 "合规审查:results/train_filtered/key_neuron.json:data/train_filtered_multi_choice_qa.json" \\
        --result_dir results/compare/
"""

import argparse
import json
import collections
import csv
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["pdf.fonttype"] = 42   # embed fonts for paper
matplotlib.rcParams["ps.fonttype"] = 42


# ── helpers ───────────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_data_samples(data_file: str) -> dict:
    return json.load(open(data_file, encoding="utf-8"))


def get_relation_name(uuid: str, data_samples: dict) -> str:
    return data_samples.get(uuid, {}).get("relation_name", "unknown")


def save_fig(fig, path_stem: Path):
    """Save as both PDF (paper) and PNG (preview)."""
    fig.savefig(path_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path_stem.with_suffix(".png"), dpi=150, bbox_inches="tight")
    print(f"Saved: {path_stem}.pdf / .png")
    plt.close(fig)


def save_latex_table(rows: list[list], headers: list[str], path: Path):
    """Write a simple LaTeX booktabs table."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[h]\n\\centering\n")
        f.write("\\begin{tabular}{" + "l" * len(headers) + "}\n")
        f.write("\\toprule\n")
        f.write(" & ".join(headers) + " \\\\\n\\midrule\n")
        for row in rows:
            f.write(" & ".join(str(c) for c in row) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    print(f"Saved: {path}")


def save_csv(rows: list[list], headers: list[str], path: Path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    print(f"Saved: {path}")


# ── Experiment 1: Layer Distribution ─────────────────────────────────────────

def compute_layer_counts(records: list[dict], data_samples: dict, n_layers: int) -> dict[str, np.ndarray]:
    cat_counts: dict[str, np.ndarray] = {}
    for rec in records:
        cat = get_relation_name(rec["uuid"], data_samples)
        if cat not in cat_counts:
            cat_counts[cat] = np.zeros(n_layers, dtype=int)
        for layer, _ in rec["neurons"]:
            if layer < n_layers:
                cat_counts[cat][layer] += 1
    return cat_counts


def exp_layer_distribution(key_neuron_file: str, data_file: str, result_dir: str, n_layers: int = 28):
    records = load_jsonl(key_neuron_file)
    data_samples = load_data_samples(data_file)
    cat_counts = compute_layer_counts(records, data_samples, n_layers)
    categories = sorted(cat_counts.keys())

    fig, axes = plt.subplots(len(categories), 1,
                             figsize=(12, 3 * len(categories)), squeeze=False)
    for i, cat in enumerate(categories):
        ax = axes[i][0]
        counts = cat_counts[cat]
        ax.bar(range(n_layers), counts, color="steelblue", alpha=0.8)
        ax.set_title(f"Category: {cat}", fontsize=11)
        ax.set_xlabel("Layer Index")
        ax.set_ylabel("Neuron Count")
        ax.set_xticks(range(0, n_layers, 2))
    plt.tight_layout()
    save_fig(fig, Path(result_dir) / "layer_distribution")

    # CSV + LaTeX
    headers = ["Category", "Total Neurons"] + [f"L{i}" for i in range(n_layers)]
    rows = [[cat, int(cat_counts[cat].sum())] + cat_counts[cat].tolist() for cat in categories]
    save_csv(rows, headers, Path(result_dir) / "layer_distribution.csv")

    # summary
    print("\n=== Layer Distribution Summary ===")
    tex_rows = []
    for cat in categories:
        counts = cat_counts[cat]
        top3 = np.argsort(counts)[::-1][:3].tolist()
        print(f"  [{cat}] total={counts.sum()}, top-3 layers: {top3}")
        tex_rows.append([cat, int(counts.sum()), ", ".join(map(str, top3))])
    save_latex_table(tex_rows, ["Category", "Total Neurons", "Top-3 Layers"],
                     Path(result_dir) / "layer_distribution_summary.tex")


# ── Experiment 2: Overlap ─────────────────────────────────────────────────────

def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    u = len(a | b)
    return len(a & b) / u if u > 0 else 0.0


def exp_overlap(key_neuron_file: str, data_file: str, result_dir: str, mode: str = "category"):
    records = load_jsonl(key_neuron_file)
    data_samples = load_data_samples(data_file)

    if mode == "query":
        labels = [rec["uuid"][:8] for rec in records]
        sets = [set(tuple(n) for n in rec["neurons"]) for rec in records]
        n = len(records)
        matrix = np.array([[jaccard(sets[i], sets[j]) for j in range(n)] for i in range(n)])

        fig, ax = plt.subplots(figsize=(max(8, n * 0.4), max(6, n * 0.4)))
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="YlOrRd")
        plt.colorbar(im, ax=ax, label="Jaccard Similarity")
        ax.set_title("Query-level Neuron Overlap")
        if n <= 40:
            ax.set_xticks(range(n)); ax.set_yticks(range(n))
            ax.set_xticklabels(labels, rotation=90, fontsize=6)
            ax.set_yticklabels(labels, fontsize=6)
        plt.tight_layout()
        save_fig(fig, Path(result_dir) / "overlap_query")

    else:  # category
        cat_sets: dict[str, set] = collections.defaultdict(set)
        for rec in records:
            cat = get_relation_name(rec["uuid"], data_samples)
            for n in rec["neurons"]:
                cat_sets[cat].add(tuple(n))

        cats = sorted(cat_sets.keys())
        n = len(cats)
        matrix = np.array([[jaccard(cat_sets[ca], cat_sets[cb]) for cb in cats] for ca in cats])

        fig, ax = plt.subplots(figsize=(max(5, n * 1.2), max(4, n * 1.0)))
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="YlOrRd")
        plt.colorbar(im, ax=ax, label="Jaccard Similarity")
        ax.set_title("Category-level Neuron Overlap")
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(cats, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(cats, fontsize=9)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=8)
        plt.tight_layout()
        save_fig(fig, Path(result_dir) / "overlap_category")

        # CSV + LaTeX
        headers = [""] + cats
        rows = [[cats[i]] + [f"{matrix[i,j]:.4f}" for j in range(n)] for i in range(n)]
        save_csv(rows, headers, Path(result_dir) / "overlap_category.csv")
        save_latex_table(rows, headers, Path(result_dir) / "overlap_category.tex")

        print("\n=== Category Overlap ===")
        for i, ca in enumerate(cats):
            for j, cb in enumerate(cats):
                if i < j:
                    print(f"  {ca} <-> {cb}: {matrix[i,j]:.4f}")


# ── Experiment 3: Intervention ────────────────────────────────────────────────

def exp_intervention(
    key_neuron_file: str, data_file: str, model_name: str,
    result_dir: str, mode: str = "suppress", update_value: float = 2.0,
):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from keyneuron.neuron_attribution._patch import patch_ff_layer, unpatch_ff_layers

    TRANSFORMER_LAYERS_ATTR = "model.layers"
    INPUT_FF_ATTR = "mlp.up_proj"
    OPTION_LETTERS = ["A", "B", "C", "D"]

    records = load_jsonl(key_neuron_file)
    data_samples = load_data_samples(data_file)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()
    option_ids = [tokenizer.convert_tokens_to_ids(o) for o in OPTION_LETTERS]

    def predict(prompt, gt):
        enc = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(**enc)
        probs = F.softmax(out.logits[:, -1, :], dim=-1)
        gt_prob = probs[0, tokenizer.convert_tokens_to_ids(gt)].item()
        pred = tokenizer.decode([max(option_ids, key=lambda o: probs[0, o].item())]).strip()
        return pred == gt, gt_prob

    results = []
    for rec in records:
        uuid = rec["uuid"]
        neurons = rec["neurons"]
        item = data_samples.get(uuid)
        if not item:
            continue
        prompts, gts = item["sentences"], item["obj_label"]
        base_c = intv_c = 0
        base_p = intv_p = 0.0
        affected = list({n[0] for n in neurons})
        for prompt, gt in zip(prompts, gts):
            ok, p = predict(prompt, gt)
            base_c += ok; base_p += p
            patch_ff_layer(model, mask_idx=-1, mode=mode, neurons=neurons,
                           transformer_layers_attr=TRANSFORMER_LAYERS_ATTR,
                           ff_attrs=INPUT_FF_ATTR, update_value=update_value)
            ok2, p2 = predict(prompt, gt)
            intv_c += ok2; intv_p += p2
            unpatch_ff_layers(model, affected, TRANSFORMER_LAYERS_ATTR, INPUT_FF_ATTR)
        n = len(prompts)
        results.append({
            "uuid": uuid,
            "relation_name": get_relation_name(uuid, data_samples),
            "base_acc": round(base_c / n, 4),
            "intv_acc": round(intv_c / n, 4),
            "base_prob": round(base_p / n, 4),
            "intv_prob": round(intv_p / n, 4),
            "acc_delta": round((intv_c - base_c) / n, 4),
        })
        print(f"[{uuid[:8]}] base={base_c/n:.2f} → intv={intv_c/n:.2f}  Δ={results[-1]['acc_delta']:+.2f}")

    # save JSON
    out_json = Path(result_dir) / f"intervention_{mode}.json"
    json.dump(results, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # category summary
    cat_data: dict[str, dict] = collections.defaultdict(lambda: {"base": [], "intv": [], "delta": []})
    for r in results:
        cat_data[r["relation_name"]]["base"].append(r["base_acc"])
        cat_data[r["relation_name"]]["intv"].append(r["intv_acc"])
        cat_data[r["relation_name"]]["delta"].append(r["acc_delta"])

    cats = sorted(cat_data.keys())
    base_means = [np.mean(cat_data[c]["base"]) for c in cats]
    intv_means = [np.mean(cat_data[c]["intv"]) for c in cats]
    deltas = [np.mean(cat_data[c]["delta"]) for c in cats]

    # side-by-side bar: baseline vs intervention
    x = np.arange(len(cats))
    w = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(max(10, len(cats) * 2), 4))

    ax = axes[0]
    ax.bar(x - w/2, base_means, w, label="Baseline", color="steelblue", alpha=0.85)
    ax.bar(x + w/2, intv_means, w, label=f"{mode.capitalize()}", color="tomato", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(cats, rotation=30, ha="right")
    ax.set_ylabel("Accuracy"); ax.set_title("Baseline vs Intervention")
    ax.legend(); ax.set_ylim(0, 1.05)

    ax2 = axes[1]
    colors = ["tomato" if d < 0 else "steelblue" for d in deltas]
    ax2.bar(cats, deltas, color=colors, alpha=0.85)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticklabels(cats, rotation=30, ha="right")
    ax2.set_ylabel("Δ Accuracy"); ax2.set_title("Accuracy Delta")

    plt.tight_layout()
    save_fig(fig, Path(result_dir) / f"intervention_{mode}")

    # CSV + LaTeX
    headers = ["Category", "Baseline Acc", f"{mode.capitalize()} Acc", "Δ Acc", "N"]
    rows = [[c, f"{np.mean(cat_data[c]['base']):.4f}",
             f"{np.mean(cat_data[c]['intv']):.4f}",
             f"{np.mean(cat_data[c]['delta']):+.4f}",
             len(cat_data[c]["delta"])] for c in cats]
    save_csv(rows, headers, Path(result_dir) / f"intervention_{mode}.csv")
    save_latex_table(rows, headers, Path(result_dir) / f"intervention_{mode}.tex")

    print(f"\n=== Intervention ({mode}) Summary ===")
    for row in rows:
        print(f"  {row}")


# ── Experiment 4: Multi-group Comparison ─────────────────────────────────────

def exp_compare(groups: list[tuple[str, str, str]], result_dir: str, n_layers: int = 28):
    """
    groups: list of (label, key_neuron_file, data_file)

    Produces:
      - compare_layer_distribution.pdf : grouped bar chart across all groups
      - compare_overlap.pdf            : side-by-side Jaccard heatmaps
      - compare_summary.csv / .tex     : neuron stats table
    """
    # ── 1. Layer distribution comparison ──
    all_counts: dict[str, np.ndarray] = {}   # group_label -> layer counts (summed over categories)
    for label, kn_file, data_file in groups:
        records = load_jsonl(kn_file)
        data_samples = load_data_samples(data_file)
        counts = np.zeros(n_layers, dtype=int)
        for rec in records:
            for layer, _ in rec["neurons"]:
                if layer < n_layers:
                    counts[layer] += 1
        all_counts[label] = counts

    x = np.arange(n_layers)
    n_groups = len(groups)
    width = 0.8 / n_groups
    colors = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=(14, 4))
    for i, (label, _, _) in enumerate(groups):
        offset = (i - n_groups / 2 + 0.5) * width
        ax.bar(x + offset, all_counts[label], width, label=label,
               color=colors[i % 10], alpha=0.85)
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Neuron Count")
    ax.set_title("Key Neuron Layer Distribution Comparison")
    ax.set_xticks(range(0, n_layers, 2))
    ax.legend()
    plt.tight_layout()
    save_fig(fig, Path(result_dir) / "compare_layer_distribution")

    # ── 2. Side-by-side Jaccard heatmaps ──
    fig, axes = plt.subplots(1, n_groups, figsize=(5 * n_groups, 4))
    if n_groups == 1:
        axes = [axes]
    for ax, (label, kn_file, data_file) in zip(axes, groups):
        records = load_jsonl(kn_file)
        data_samples = load_data_samples(data_file)
        cat_sets: dict[str, set] = collections.defaultdict(set)
        for rec in records:
            cat = get_relation_name(rec["uuid"], data_samples)
            for n in rec["neurons"]:
                cat_sets[cat].add(tuple(n))
        cats = sorted(cat_sets.keys())
        n = len(cats)
        matrix = np.array([[jaccard(cat_sets[ca], cat_sets[cb]) for cb in cats] for ca in cats])
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="YlOrRd")
        ax.set_title(label, fontsize=10)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(cats, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(cats, fontsize=7)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=6)
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    save_fig(fig, Path(result_dir) / "compare_overlap")

    # ── 3. Summary table ──
    headers = ["Group", "Queries", "Total Neurons", "Avg Neurons/Query",
               "Top-3 Layers", "Max Layer Concentration"]
    rows = []
    for label, kn_file, _ in groups:
        records = load_jsonl(kn_file)
        total = sum(len(r["neurons"]) for r in records)
        avg = total / len(records) if records else 0
        counts = all_counts[label]
        top3 = np.argsort(counts)[::-1][:3].tolist()
        max_conc = f"{counts.max() / counts.sum() * 100:.1f}%" if counts.sum() > 0 else "N/A"
        rows.append([label, len(records), total, f"{avg:.1f}", str(top3), max_conc])

    save_csv(rows, headers, Path(result_dir) / "compare_summary.csv")
    save_latex_table(rows, headers, Path(result_dir) / "compare_summary.tex")

    print("\n=== Comparison Summary ===")
    for row in rows:
        print(f"  {row}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True,
                        choices=["layer_distribution", "overlap", "intervention", "compare"])
    parser.add_argument("--key_neuron_file", default="results/key_neuron.json")
    parser.add_argument("--data", default="data/train_filtered_multi_choice_qa.json")
    parser.add_argument("--result_dir", default="results/analysis/")
    parser.add_argument("--n_layers", type=int, default=36,
                        help="Number of transformer layers (36 for Qwen3-4B, 28 for 7B).")
    parser.add_argument("--overlap_mode", default="category", choices=["query", "category"])
    parser.add_argument("--model", default="/data2/zyl2023/pretrained_models/Qwen3-4B-Instruct")
    parser.add_argument("--mode", default="suppress", choices=["suppress", "enhance"])
    parser.add_argument("--update_value", type=float, default=2.0)
    parser.add_argument("--groups", nargs="+",
                        help='For --exp compare. Format: "标签:key_neuron.json:data.json"')
    return parser.parse_args()


def main():
    args = parse_args()
    Path(args.result_dir).mkdir(parents=True, exist_ok=True)

    if args.exp == "layer_distribution":
        exp_layer_distribution(args.key_neuron_file, args.data, args.result_dir, args.n_layers)

    elif args.exp == "overlap":
        exp_overlap(args.key_neuron_file, args.data, args.result_dir, args.overlap_mode)

    elif args.exp == "intervention":
        exp_intervention(args.key_neuron_file, args.data, args.model,
                         args.result_dir, args.mode, args.update_value)

    elif args.exp == "compare":
        if not args.groups:
            raise ValueError("--groups required for compare experiment")
        groups = []
        for g in args.groups:
            parts = g.split(":")
            assert len(parts) == 3, f"Group format: 标签:key_neuron.json:data.json, got: {g}"
            groups.append(tuple(parts))
        exp_compare(groups, args.result_dir, args.n_layers)


if __name__ == "__main__":
    main()
