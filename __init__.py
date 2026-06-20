"""
QA-SparseVLM: Question-Adaptive Visual Token Pruning for Efficient VLM Inference.

A lightweight Question-to-Sparsity Classifier trained via REINFORCE that
dynamically adjusts visual token pruning based on question complexity.
"""

__version__ = "0.1.0"

from classifier import QuestionToSparsityClassifier
from dataset import MultiBenchmarkDataset, BenchmarkDataset

__all__ = [
    "QuestionToSparsityClassifier",
    "MultiBenchmarkDataset",
    "BenchmarkDataset",
]
