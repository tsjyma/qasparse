"""
Dataset loading and preprocessing for QA-SparseVLM.

Loads data from 7 multimodal benchmarks (GQA, MMBench, MME, POPE, ScienceQA,
SEED-Bench, TextVQA) and creates a unified training dataset with balanced
sampling across benchmarks.

Each dataset has a different format (parquet with bytes, parquet with file refs,
etc.). This module handles all formats and returns consistent (image, question,
answer) tuples.
"""

import io
import os
import json
import glob
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Iterator

import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, IterableDataset

from config import (
    BENCHMARKS,
    DATASET_CONFIG,
    DATASET_ROOT,
)


def load_parquet(path: str) -> pd.DataFrame:
    """Load a parquet file, handling glob patterns."""
    if '*' in path:
        files = sorted(glob.glob(path))
        if not files:
            raise FileNotFoundError(f"No files match pattern: {path}")
        dfs = [pd.read_parquet(f) for f in files]
        return pd.concat(dfs, ignore_index=True)
    return pd.read_parquet(path)


def array_to_image(arr) -> Image.Image:
    """Convert a numpy array or bytes to PIL Image.

    Handles multiple formats found across benchmarks:
    - bytes (JPEG/PNG encoded)
    - numpy.ndarray (H, W, C) in uint8
    - numpy.ndarray with dtype=object (containing dict with 'bytes')
    - dict with 'bytes' key
    """
    import numpy as np

    if isinstance(arr, bytes):
        return Image.open(io.BytesIO(arr)).convert('RGB')
    elif isinstance(arr, np.ndarray):
        # Object array: extract the element
        if arr.dtype == object:
            if arr.size > 0:
                return array_to_image(arr.flat[0])
            raise ValueError("Empty object array, cannot convert to image")
        # Regular image array (H, W, C) or (H, W)
        elif arr.dtype == np.uint8 and arr.ndim == 3:
            return Image.fromarray(arr).convert('RGB')
        elif arr.dtype == np.uint8 and arr.ndim == 2:
            return Image.fromarray(arr, mode='L').convert('RGB')
        else:
            # Try to interpret as encoded bytes
            return Image.open(io.BytesIO(arr.tobytes())).convert('RGB')
    elif isinstance(arr, dict) and 'bytes' in arr:
        return Image.open(io.BytesIO(arr['bytes'])).convert('RGB')
    else:
        raise TypeError(f"Cannot convert type {type(arr)} to PIL Image")


def bytes_to_image(image_bytes: bytes) -> Image.Image:
    """Convert raw bytes to PIL Image. (Legacy wrapper)"""
    return array_to_image(image_bytes)


def load_image_from_file(image_dir: str, image_id: str) -> Image.Image:
    """Load an image from a file directory by image ID.

    Tries common extensions and patterns.
    """
    extensions = ['.jpg', '.jpeg', '.png', '.webp', '.gif']
    for ext in extensions:
        path = os.path.join(image_dir, f"{image_id}{ext}")
        if os.path.exists(path):
            return Image.open(path).convert('RGB')
    # Try without extension
    path = os.path.join(image_dir, image_id)
    if os.path.exists(path):
        return Image.open(path).convert('RGB')
    raise FileNotFoundError(f"Image not found for id '{image_id}' in {image_dir}")


def format_multiple_choice(question: str, choices: List[str]) -> str:
    """Format a multiple-choice question with options."""
    # If choices already have labels (e.g. "A: text"), don't add prefixes
    if all(c.startswith(('A:', 'B:', 'C:', 'D:', 'A.', 'B.', 'C.', 'D.')) for c in choices[:4]):
        options_text = "\n".join(choices)
    else:
        labels = [chr(ord('A') + i) for i in range(len(choices))]
        options_text = "\n".join(f"{l}. {c}" for l, c in zip(labels, choices))
    return f"{question}\n{options_text}"


def format_answer(raw_answer) -> str:
    """Normalize answer to a string."""
    if raw_answer is None:
        return ""
    # textvqa: numpy array of 10 annotator answers → use first
    if hasattr(raw_answer, 'tolist') and not isinstance(raw_answer, (str, list)):
        arr = raw_answer.tolist()
        if isinstance(arr, list):
            non_empty = [str(a).strip() for a in arr if str(a).strip()]
            return non_empty[0] if non_empty else ""
        # scalar (e.g. numpy int/float): fall through
    if isinstance(raw_answer, list):
        return ", ".join(str(a) for a in raw_answer)
    if isinstance(raw_answer, (int, float)):
        return str(raw_answer)
    return str(raw_answer).strip()


class BenchmarkDataset(Dataset):
    """
    Dataset for a single benchmark, handling format-specific loading.

    Each benchmark has its own parquet structure; this class normalizes them
    into a consistent interface returning (image, question, answer) tuples.
    """

    def __init__(
        self,
        benchmark_name: str,
        split: str = "test",
        max_samples: Optional[int] = None,
        sample_ratio: Optional[float] = None,
    ):
        self.benchmark_name = benchmark_name
        self.split = split
        self.config = DATASET_CONFIG[benchmark_name]

        # Load question data
        data_dir = os.path.join(DATASET_ROOT, self.config["data_dir"])
        parquet_rel = self.config["question_parquet"]
        parquet_path = os.path.join(data_dir, parquet_rel)
        self.df = load_parquet(parquet_path)

        # Determine sample count
        if max_samples is not None:
            n = min(max_samples, len(self.df))
        elif sample_ratio is not None:
            n = max(1, int(len(self.df) * sample_ratio))
        else:
            n = len(self.df)

        # Save original row indices BEFORE sampling (for traceability)
        # Also save full-df duplicate info for id_col before sampling
        id_col = self.config.get("id_col")
        self._id_has_dupes_full = False
        if id_col and id_col in self.df.columns:
            self._id_has_dupes_full = self.df[id_col].astype(str).duplicated().any()

        if n < len(self.df):
            self._orig_indices = self.df.sample(n=n, random_state=42).index.tolist()
            self.df = self.df.loc[self._orig_indices].reset_index(drop=True)
        else:
            self._orig_indices = self.df.index.tolist()

        # Set up image loading
        self.image_col_type = self.config.get("image_col_type", "bytes")
        if self.image_col_type == "file":
            self.image_dir = os.path.join(DATASET_ROOT, self.config["image_dir"])

        # Load separate image parquet if needed (ScienceQA, GQA, etc.)
        if self.image_col_type == "separate_parquet":
            img_rel = self.config["image_dir"]
            self.image_df = load_parquet(os.path.join(data_dir, img_rel))
            # ScienceQA-FULL > ScienceQA-IMG: some questions have no image.
            # Filter to only keep samples that have a corresponding image.
            img_len = len(self.image_df)
            valid_mask = [i < img_len for i in self._orig_indices]
            n_dropped = sum(1 for v in valid_mask if not v)
            if n_dropped > 0:
                self._orig_indices = [i for i, v in zip(self._orig_indices, valid_mask) if v]
                self.df = self.df.loc[valid_mask].reset_index(drop=True)
                self.image_df = self.image_df.iloc[self._orig_indices].reset_index(drop=True)
                print(f"[{benchmark_name}] Dropped {n_dropped} questions without image, "
                      f"keeping {len(self.df)} samples")

        # GQA: images in separate parquet(s) keyed by imageId
        if self.image_col_type == "gqa_parquet":
            img_rel = self.config["image_parquet"]
            img_path = os.path.join(data_dir, img_rel)
            # Support glob patterns for multi-file image sets
            self.image_df = load_parquet(img_path)
            # Build lookup: imageId -> image bytes
            self.image_lookup = {}
            for _, row in self.image_df.iterrows():
                img_id = str(row["id"])
                img_data = row["image"]
                if isinstance(img_data, dict) and "bytes" in img_data:
                    self.image_lookup[img_id] = img_data["bytes"]
                elif isinstance(img_data, bytes):
                    self.image_lookup[img_id] = img_data

        print(f"[{benchmark_name}] Loaded {len(self.df)} samples")

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, idx: int) -> Image.Image:
        """Load image for the given index."""
        if self.image_col_type == "bytes":
            row = self.df.iloc[idx]
            image_data = row[self.config["image_col"]]
            return array_to_image(image_data)

        elif self.image_col_type == "file":
            row = self.df.iloc[idx]
            image_id = str(row[self.config["image_id_col"]])
            return load_image_from_file(self.image_dir, image_id)

        elif self.image_col_type == "separate_parquet":
            row = self.image_df.iloc[idx]
            image_data = row["image"]
            return array_to_image(image_data)

        elif self.image_col_type == "gqa_parquet":
            row = self.df.iloc[idx]
            image_id = str(row[self.config["image_id_col"]])
            if image_id in self.image_lookup:
                return array_to_image(self.image_lookup[image_id])
            raise FileNotFoundError(f"GQA image '{image_id}' not found in lookup")

        raise ValueError(f"Unknown image column type: {self.image_col_type}")

    def _get_question(self, idx: int) -> str:
        """Get the question text for the given index."""
        row = self.df.iloc[idx]
        question = str(row[self.config["question_col"]])

        # Handle multiple choice formatting
        if "options_cols" in self.config:
            choices = []
            for col in self.config["options_cols"]:
                val = row.get(col)
                if val is not None and str(val).lower() != "nan":
                    if col == "choices":
                        # ScienceQA: choices can be list, numpy array, or string
                        if isinstance(val, list):
                            choices = val
                        elif hasattr(val, 'tolist'):
                            # numpy array
                            choices = val.tolist()
                        elif isinstance(val, str):
                            import ast
                            try:
                                choices = ast.literal_eval(val)
                            except (ValueError, SyntaxError):
                                choices = [val]
                    else:
                        choices.append(f"{col}: {val}")
            if choices:
                question = format_multiple_choice(question, choices)

        # Add hint if available (ScienceQA)
        if "hint_col" in self.config:
            hint = row.get(self.config["hint_col"])
            if hint is not None and str(hint).lower() != "nan" and str(hint).strip():
                question = f"Hint: {hint}\n{question}"

        return question

    def _get_answer(self, idx: int) -> str:
        """Get the ground truth answer for the given index."""
        row = self.df.iloc[idx]
        answer_col = self.config["answer_col"]
        if answer_col is None:
            return ""
        return format_answer(row[answer_col])

    def __getitem__(self, idx: int) -> Dict:
        try:
            image = self._load_image(idx)
        except Exception as e:
            # If image loading fails, return a placeholder
            print(f"[{self.benchmark_name}] Image load failed for idx {idx}: {e}")
            image = Image.new('RGB', (336, 336), color=(128, 128, 128))

        question = self._get_question(idx)
        answer = self._get_answer(idx)

        # Original ID from the dataset (for traceability back to source)
        original_id = None
        id_col = self.config.get("id_col")
        orig_row_idx = self._orig_indices[idx] if hasattr(self, '_orig_indices') else idx

        if id_col and id_col in self.df.columns:
            val = self.df.iloc[idx][id_col]
            if self._id_has_dupes_full:
                # Use row suffix to disambiguate (id_col has duplicates in full dataset)
                original_id = f"{val}#row{orig_row_idx}"
            else:
                original_id = str(val)
        else:
            # No id_col: use original row index
            original_id = f"row_{orig_row_idx}"

        return {
            "image": image,
            "question": question,
            "answer": answer,
            "benchmark": self.benchmark_name,
            "index": idx,
            "original_id": original_id,
        }


class MultiBenchmarkDataset(Dataset):
    """
    Unified dataset that evenly samples from multiple benchmarks.

    Builds a balanced training set by sampling from each benchmark
    and concatenating them. Supports both fixed-count and ratio-based sampling.

    Optionally accepts a filtered_data list to only include pre-filtered
    (benchmark, index) pairs that pass the answerability test.
    """

    def __init__(
        self,
        benchmarks: Optional[List[str]] = None,
        split: str = "test",
        samples_per_benchmark: Optional[int] = None,
        sample_ratio: Optional[float] = None,
        min_samples: int = 10,
        seed: int = 42,
        filtered_data: Optional[List[Dict]] = None,
    ):
        if benchmarks is None:
            benchmarks = BENCHMARKS

        self.benchmarks = benchmarks
        self.split = split

        # Load each benchmark
        self.sub_datasets: Dict[str, BenchmarkDataset] = {}
        self.offsets: Dict[str, Tuple[int, int]] = {}  # benchmark -> (start, end)

        # If filtered data provided, use only those indices
        if filtered_data is not None:
            # Group filtered indices by benchmark
            filtered_by_bm: Dict[str, List[int]] = defaultdict(list)
            for item in filtered_data:
                filtered_by_bm[item["benchmark"]].append(item["index"])

            offset = 0
            for name in benchmarks:
                try:
                    ds = BenchmarkDataset(
                        benchmark_name=name, split=split,
                        max_samples=None, sample_ratio=None,
                    )
                    # Only keep filtered indices for this benchmark
                    if name in filtered_by_bm:
                        valid_indices = [i for i in filtered_by_bm[name] if i < len(ds)]
                        if valid_indices:
                            ds.df = ds.df.iloc[valid_indices].reset_index(drop=True)
                        else:
                            ds.df = ds.df.iloc[:0]  # Empty
                    else:
                        ds.df = ds.df.iloc[:0]  # Empty

                    if len(ds) > 0:
                        self.sub_datasets[name] = ds
                        self.offsets[name] = (offset, offset + len(ds))
                        offset += len(ds)
                except Exception as e:
                    print(f"[Warning] Failed to load {name}: {e}")

            self._total_length = offset
            print(f"[MultiBenchmark] Filtered: {self._total_length} samples "
                  f"across {len(self.sub_datasets)} benchmarks")
            return

        # Standard loading (no filter)
        offset = 0
        for name in benchmarks:
            try:
                ds = BenchmarkDataset(
                    benchmark_name=name,
                    split=split,
                    max_samples=samples_per_benchmark,
                    sample_ratio=sample_ratio,
                )
                # Enforce minimum samples for very small benchmarks
                if len(ds) < min_samples and sample_ratio is not None:
                    ds = BenchmarkDataset(
                        benchmark_name=name,
                        split=split,
                        max_samples=min_samples,
                    )
                self.sub_datasets[name] = ds
                self.offsets[name] = (offset, offset + len(ds))
                offset += len(ds)
            except Exception as e:
                print(f"[Warning] Failed to load {name}: {e}")

        self._total_length = offset
        print(f"[MultiBenchmark] Total samples: {self._total_length} "
              f"across {len(self.sub_datasets)} benchmarks")

    def __len__(self) -> int:
        return self._total_length

    def _find_sub_dataset(self, idx: int) -> Tuple[str, int]:
        """Find which sub-dataset and local index a global index maps to."""
        for name, (start, end) in self.offsets.items():
            if start <= idx < end:
                return name, idx - start
        raise IndexError(f"Index {idx} out of range [0, {self._total_length})")

    def __getitem__(self, idx: int) -> Dict:
        name, local_idx = self._find_sub_dataset(idx)
        return self.sub_datasets[name][local_idx]

    def get_benchmark_counts(self) -> Dict[str, int]:
        """Get the number of samples per benchmark."""
        return {name: len(ds) for name, ds in self.sub_datasets.items()}


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 0,
    seed: int = 42,
):
    """Create a DataLoader with a custom collate function for multimodal data.

    The collate function handles PIL Images by keeping them as a list
    (not stacking) since they have different sizes.
    """
    def collate_fn(batch: List[Dict]) -> Dict:
        images = [item["image"] for item in batch]
        questions = [item["question"] for item in batch]
        answers = [item["answer"] for item in batch]
        benchmarks = [item["benchmark"] for item in batch]
        indices = [item["index"] for item in batch]
        return {
            "images": images,
            "questions": questions,
            "answers": answers,
            "benchmarks": benchmarks,
            "indices": indices,
        }

    generator = torch.Generator()
    generator.manual_seed(seed)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        generator=generator,
        pin_memory=True,
    )
