"""
Run the KeyNeuron pipeline on a custom dataset.

Usage:
    python run_keyneuron.py --data data/train_filtered_multi_choice_qa.json \
                            --model meta-llama/Llama-2-7b-chat-hf \
                            --result_dir results/train_filtered/
"""

import argparse
import json
import os
from pathlib import Path

from keyneuron import KeyNeuron


def parse_args():
    parser = argparse.ArgumentParser(description="Extract query-relevant neurons using KeyNeuron.")
    parser.add_argument(
        "--data",
        type=str,
        default="data/train_filtered_multi_choice_qa.json",
        help="Path to the multi-choice QA JSON file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="/data2/zyl2023/pretrained_models/Qwen2.5-7B-Instruct",
        help="HuggingFace model ID (instruction-aligned models recommended).",
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        default="results/",
        help="Directory to store output files.",
    )
    parser.add_argument(
        "--attr_threshold",
        type=float,
        default=0.2,
        help="Relative attribution threshold for filtering neurons (default: 0.2).",
    )
    parser.add_argument(
        "--common_threshold",
        type=float,
        default=0.3,
        help="Frequency threshold for identifying common (non-query-specific) neurons (default: 0.3).",
    )
    parser.add_argument(
        "--top_v",
        type=int,
        default=20,
        help="Number of top key neurons to extract per query (default: 20).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for integrated gradient computation (default: 8).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=16,
        help="Number of integration steps for gradient estimation (default: 16).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Load dataset
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    data_samples = json.load(open(data_path, encoding="utf-8"))
    total = len(data_samples)
    print(f"Loaded {total} samples from {data_path}")
    print("\nSample preview (index / uuid / relation_name / seq_len):")
    for i, (uuid, item) in enumerate(data_samples.items()):
        seq_len = len(item["sentences"][0])
        print(f"  [{i+1:>4}/{total}] {uuid[:8]}  {item.get('relation_name',''):<30}  chars={seq_len}")
    print()

    # Ensure result directory exists
    os.makedirs(args.result_dir, exist_ok=True)

    # Initialize and run KeyNeuron pipeline
    KN = KeyNeuron(
        model_name=args.model,
        data_samples=data_samples,
        result_dir=args.result_dir,
        attr_threshold=args.attr_threshold,
        common_threshold=args.common_threshold,
        top_v=args.top_v,
        batch_size=args.batch_size,
        steps=args.steps,
        option_letters=["A", "B", "C", "D"],
    )
    KN._extract_key_neuron()

    print(f"\nDone. Results saved to: {args.result_dir}")
    print(f"  neuron_attr_score.json  — raw neuron attribution scores per query")
    print(f"  common_neuron.json      — cross-query common neurons")
    print(f"  key_neuron.json         — top-{args.top_v} query-relevant neurons per query")


if __name__ == "__main__":
    main()
