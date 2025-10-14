"""
DraftSelect: Training-free KV cache selection for speculative decoding.

This package implements selective token retention in the KV cache during
speculative decoding with draft models, reducing memory traffic and computation
while maintaining generation quality.
"""

__version__ = "1.0.0"
__author__ = "TokenSelect Research Team"

from .models import ModelManager, ModelConfig
from .cache_selection import (
    CacheConfig,
    CacheSelector,
    get_preset_config,
    list_presets
)
from .benchmark import Benchmarker, BenchmarkResult
from .prompts import PromptLoader

__all__ = [
    "ModelManager",
    "ModelConfig",
    "CacheConfig",
    "CacheSelector",
    "get_preset_config",
    "list_presets",
    "Benchmarker",
    "BenchmarkResult",
    "PromptLoader",
]
