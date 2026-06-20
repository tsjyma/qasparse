#!/usr/bin/env python3
"""
Configurable Test Set Sampler for QA-SparseVLM.

Extracts a user-specified proportion of samples from each benchmark's test set
(or any split) and saves them as JSONL files for evaluation. Supports
reproducible sampling via a fixed random seed.

Usage:
    # Sample 10% from all benchmarks
    python sample_test.py --ratio 0.1

    # Sample 5% from specific benchmarks with custom seed
    python sample_test.py --ratio 0.05 --benchmarks GQA MME POPE --seed 123

    # Sample exactly N samples per benchmark
    python sample_test.py --num_samples 100 --benchmarks ScienceQA

    # Sample from training split
    python sample_test.py --split train --ratio 0.02

Output:
    Sampled data is saved to data/sampled/<split>_ratio_<ratio>_seed_<seed>/
    One JSONL file per benchmark containing the sampled samples.
    Also saves sampling metadata (seed, ratio, indices) for reproducibility.
"""

import os
import sys
import json
import argparse
import random
import glob
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    BENCHMARKS,
    DATASET_CONFIG,
    DATASET_ROOT,
    DEFAULT_TEST_SAMPLE_RATIO,
    OUTPUT_DIR,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sample a configurable proportion of test data from benchmarks"
    )
    parser.add_argument(
        "--ratio", type=float, default=DEFAULT_TEST_SAMPLE_RATIO,
        help=f"Proportion of data to sample (default: {DEFAULT_TEST_SAMPLE_RATIO})"
    )
    parser.add_argument(
        "--num_samples", type=int, default=None,
        help="Exact number of samples per benchmark (overrides --ratio)"
    )
    parser.add_argument(
        "--benchmarks", nargs="+", default=BENCHMARKS,
        help=f"Benchmarks to sample from (default: all {len(BENCHMARKS)})"
    )
    parser.add_argument(
        "--split", type=str, default="test",
        help="Dataset split to sample from (default: test)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--output_dir", type=str, default=os.path.join(OUTPUT_DIR, "data", "sampled"),
        help="Directory to save sampled data"
    )
    parser.add_argument(
        "--dataset_root", type=str, default=DATASET_ROOT,
        help="Root directory containing benchmark datasets"
    )
    parser.add_argument(
        "--format", type=str, choices=["jsonl", "parquet", "both"], default="jsonl",
        help="Output format (default: jsonl)"
    )
    return parser.parse_args()


def load_benchmark_data(benchmark: str, dataset_root: str, split: str) -> pd.DataFrame:
    """
    Load all parquet files for a benchmark split.

    Handles the diverse file layouts across benchmarks.
    """
    config = DATASET_CONFIG[benchmark]
    data_dir = os.path.join(dataset_root, config["data_dir"])

    # Strategy 1: Use the configured parquet path
    parquet_rel = config.get("question_parquet")
    if parquet_rel:
        parquet_path = os.path.join(data_dir, parquet_rel)
        # Support glob patterns
        if '*' in parquet_path:
            files = sorted(glob.glob(parquet_path))
        elif os.path.exists(parquet_path):
            files = [parquet_path]
        else:
            files = []
        if files:
            dfs = [pd.read_parquet(f) for f in files]
            return pd.concat(dfs, ignore_index=True)

    # Strategy 2: Search for parquet files matching the split
    search_patterns = [
        os.path.join(data_dir, "data", f"{split}-*.parquet"),
        os.path.join(data_dir, f"{split}-*.parquet"),
        os.path.join(data_dir, "**", f"{split}-*.parquet"),
    ]

    for pattern in search_patterns:
        files = sorted(glob.glob(pattern, recursive=True))
        if files:
            dfs = [pd.read_parquet(f) for f in files]
            return pd.concat(dfs, ignore_index=True)

    # Strategy 3: For datasets like MMBench with language subdirs
    lang_dirs = ["en", "cn", "cc"]
    for lang in lang_dirs:
        pattern = os.path.join(data_dir, lang, f"{split}-*.parquet")
        files = sorted(glob.glob(pattern))
        if files:
            dfs = [pd.read_parquet(f) for f in files]
            return pd.concat(dfs, ignore_index=True)

    raise FileNotFoundError(
        f"Could not find parquet files for {benchmark} split '{split}' in {data_dir}"
    )


def sample_dataframe(
    df: pd.DataFrame,
    ratio: Optional[float] = None,
    num_samples: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Sample a subset from the dataframe.

    Args:
        df: Input dataframe.
        ratio: Proportion to sample (0.0 to 1.0).
        num_samples: Exact number of samples (takes precedence).
        seed: Random seed.

    Returns:
        Sampled dataframe.
    """
    total = len(df)
    if num_samples is not None:
        n = min(num_samples, total)
    elif ratio is not None:
        n = max(1, int(total * ratio))
    else:
        n = total

    if n >= total:
        print(f"  -> Using all {total} samples (requested >= total)")
        return df

    sampled = df.sample(n=n, random_state=seed).reset_index(drop=True)
    return sampled


def convert_row_to_dict(row: pd.Series, benchmark: str) -> Dict:
    """
    Convert a dataframe row to a JSON-serializable dictionary.

    Handles binary image data by converting to base64 or skipping.
    """
    config = DATASET_CONFIG.get(benchmark, {})
    result = {}

    for col in row.index:
        val = row[col]

        # Handle binary/bytes data
        if isinstance(val, bytes):
            # Store image size info but not the bytes themselves
            try:
                from PIL import Image
                import io
                img = Image.open(io.BytesIO(val))
                result[col] = f"<image: {img.size[0]}x{img.size[1]}>"
                result[f"{col}_size"] = list(img.size)
                # Option to save as base64 (uncomment if needed)
                # import base64
                # result[f"{col}_base64"] = base64.b64encode(val).decode('utf-8')
            except Exception:
                result[col] = f"<bytes: {len(val)} bytes>"

        elif isinstance(val, dict) and "bytes" in val:
            try:
                from PIL import Image
                import io
                img = Image.open(io.BytesIO(val["bytes"]))
                result[col] = f"<image: {img.size[0]}x{img.size[1]}>"
                result[f"{col}_size"] = list(img.size)
            except Exception:
                result[col] = "<image dict>"

        elif isinstance(val, (np.integer,)):
            result[col] = int(val)
        elif isinstance(val, (np.floating,)):
            result[col] = float(val)
        elif isinstance(val, np.ndarray):
            result[col] = val.tolist()
        elif isinstance(val, (str, int, float, bool, list, dict, type(None))):
            result[col] = val
        else:
            result[col] = str(val)

    result["_benchmark"] = benchmark
    return result


def main():
    args = parse_args()

    # Create output directory with descriptive name
    if args.num_samples is not None:
        dir_name = f"{args.split}_n_{args.num_samples}_seed_{args.seed}"
    else:
        dir_name = f"{args.split}_ratio_{args.ratio}_seed_{args.seed}"

    output_dir = os.path.join(args.output_dir, dir_name)
    os.makedirs(output_dir, exist_ok=True)

    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Metadata
    metadata = {
        "created_at": datetime.now().isoformat(),
        "seed": args.seed,
        "ratio": args.ratio if args.num_samples is None else None,
        "num_samples_per_benchmark": args.num_samples,
        "split": args.split,
        "benchmarks": args.benchmarks,
        "dataset_root": args.dataset_root,
    }
    per_benchmark_stats = {}

    print("=" * 60)
    print("QA-SparseVLM Test Set Sampler")
    print("=" * 60)
    print(f"Seed: {args.seed}")
    print(f"Split: {args.split}")
    if args.num_samples:
        print(f"Samples per benchmark: {args.num_samples}")
    else:
        print(f"Ratio: {args.ratio} ({args.ratio*100:.1f}%)")
    print(f"Benchmarks: {args.benchmarks}")
    print(f"Output: {output_dir}")
    print("-" * 60)

    for benchmark in args.benchmarks:
        try:
            print(f"\n[{benchmark}] Loading {args.split} data...")
            df = load_benchmark_data(benchmark, args.dataset_root, args.split)
            print(f"  Total available: {len(df)} samples")

            # Sample
            sampled_df = sample_dataframe(
                df,
                ratio=args.ratio if args.num_samples is None else None,
                num_samples=args.num_samples,
                seed=args.seed,
            )
            n_sampled = len(sampled_df)
            print(f"  Sampled: {n_sampled} samples ({n_sampled/len(df)*100:.1f}%)")

            # Save indices for reproducibility
            indices_file = os.path.join(output_dir, f"{benchmark}_indices.json")
            with open(indices_file, "w") as f:
                json.dump({
                    "benchmark": benchmark,
                    "original_indices": sampled_df.index.tolist(),
                    "n_total": len(df),
                    "n_sampled": n_sampled,
                }, f, indent=2)

            # Convert to dictionary format and save
            if args.format in ("jsonl", "both"):
                jsonl_file = os.path.join(output_dir, f"{benchmark}.jsonl")
                with open(jsonl_file, "w") as f:
                    for _, row in sampled_df.iterrows():
                        record = convert_row_to_dict(row, benchmark)
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"  Saved: {jsonl_file}")

            if args.format in ("parquet", "both"):
                parquet_file = os.path.join(output_dir, f"{benchmark}.parquet")
                sampled_df.to_parquet(parquet_file, index=False)
                print(f"  Saved: {parquet_file}")

            per_benchmark_stats[benchmark] = {
                "total": len(df),
                "sampled": n_sampled,
                "ratio": n_sampled / len(df),
            }

        except FileNotFoundError as e:
            print(f"  [SKIP] {e}")
        except Exception as e:
            print(f"  [ERROR] {e}")
            import traceback
            traceback.print_exc()

    # Save metadata
    metadata["per_benchmark_stats"] = per_benchmark_stats
    metadata_file = os.path.join(output_dir, "sampling_metadata.json")
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print("Sampling Summary")
    print("=" * 60)
    total_sampled = sum(s["sampled"] for s in per_benchmark_stats.values())
    total_available = sum(s["total"] for s in per_benchmark_stats.values())
    print(f"Benchmarks processed: {len(per_benchmark_stats)}/{len(args.benchmarks)}")
    print(f"Total samples: {total_sampled} / {total_available} "
          f"({total_sampled/total_available*100:.1f}%)" if total_available > 0 else "")
    for benchmark, stats in per_benchmark_stats.items():
        print(f"  {benchmark:15s}: {stats['sampled']:6d} / {stats['total']:6d} "
              f"({stats['ratio']*100:5.1f}%)")
    print(f"\nOutput directory: {output_dir}")
    print(f"Metadata file: {metadata_file}")


if __name__ == "__main__":
    main()
