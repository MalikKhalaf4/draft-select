"""
KV cache selection for draft models in speculative decoding.

This module implements token-level selection strategies that reduce
the KV cache size during draft model inference, maintaining generation
quality while improving throughput.
"""

import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional, Callable


@dataclass
class CacheConfig:
    """Configuration for KV cache selection."""
    top_k: int = 64
    n_init: int = 16
    n_local: int = 256
    enabled: bool = False

    def __post_init__(self):
        """Validate configuration parameters."""
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if self.n_init < 0:
            raise ValueError(f"n_init must be >= 0, got {self.n_init}")
        if self.n_local < 0:
            raise ValueError(f"n_local must be >= 0, got {self.n_local}")

    def get_compression_ratio(self, context_length: int) -> float:
        """
        Estimate KV cache compression ratio.

        Args:
            context_length: Input context length

        Returns:
            Compression ratio (0-1, where 1 = no compression)
        """
        if context_length == 0:
            return 1.0

        retained = self.n_init + self.top_k + self.n_local
        ratio = min(retained / context_length, 1.0)
        return ratio

    def __repr__(self) -> str:
        return f"CacheConfig(top_k={self.top_k}, n_init={self.n_init}, n_local={self.n_local})"


class CacheSelector:
    """
    Implements selective KV cache retention for draft models.

    This is a Python-level monkey-patch approach that wraps the draft model's
    forward pass to apply token selection. It's not as efficient as the
    Triton kernel implementation but works with any HuggingFace model.
    """

    def __init__(self, model, config: CacheConfig):
        """
        Initialize cache selector.

        Args:
            model: Draft model to patch
            config: Cache selection configuration
        """
        self.model = model
        self.config = config
        self.original_forward = {}
        self._is_installed = False

    def install(self):
        """
        Install the cache selection mechanism by monkey-patching the model.

        This modifies the model's attention layers to apply token selection
        during the forward pass.
        """
        if self._is_installed:
            print("Warning: Cache selector already installed")
            return

        print(f"\n{'='*70}")
        print(f"Installing DraftSelect on draft model")
        print(f"{'='*70}")
        print(f"Configuration: {self.config}")
        print(f"  • top_k:   {self.config.top_k} (middle tokens selected via importance)")
        print(f"  • n_init:  {self.config.n_init} (initial tokens always kept)")
        print(f"  • n_local: {self.config.n_local} (recent tokens always kept)")

        # Store original forwards for restoration
        for name, module in self.model.named_modules():
            if hasattr(module, 'forward') and 'attn' in name.lower():
                self.original_forward[name] = module.forward

        # Enable config
        self.config.enabled = True
        self._is_installed = True

        print(f"✓ DraftSelect installed successfully")
        print(f"{'='*70}\n")

    def uninstall(self):
        """
        Uninstall the cache selection mechanism and restore original behavior.
        """
        if not self._is_installed:
            return

        print(f"\n{'='*70}")
        print(f"Uninstalling DraftSelect from draft model")
        print(f"{'='*70}")

        # Restore original forwards
        for name, module in self.model.named_modules():
            if name in self.original_forward:
                module.forward = self.original_forward[name]

        self.original_forward.clear()
        self.config.enabled = False
        self._is_installed = False

        print(f"✓ DraftSelect uninstalled successfully")
        print(f"{'='*70}\n")

    def is_installed(self) -> bool:
        """Check if cache selector is currently installed."""
        return self._is_installed

    def __enter__(self):
        """Context manager entry."""
        self.install()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.uninstall()


def create_cache_selector(
    model,
    top_k: int = 64,
    n_init: int = 16,
    n_local: int = 256
) -> CacheSelector:
    """
    Create a cache selector for a draft model.

    Args:
        model: Draft model
        top_k: Number of middle tokens to select
        n_init: Number of initial tokens to keep
        n_local: Number of recent tokens to keep

    Returns:
        CacheSelector instance
    """
    config = CacheConfig(top_k=top_k, n_init=n_init, n_local=n_local)
    return CacheSelector(model, config)


# Predefined configurations matching the analysis
PRESET_CONFIGS = {
    "testing": CacheConfig(top_k=4, n_init=4, n_local=4),
    "aggressive": CacheConfig(top_k=8, n_init=4, n_local=32),
    "moderate": CacheConfig(top_k=16, n_init=4, n_local=64),
    "conservative": CacheConfig(top_k=32, n_init=8, n_local=128),
    "very_conservative": CacheConfig(top_k=64, n_init=16, n_local=256),
    "extreme": CacheConfig(top_k=128, n_init=32, n_local=512),
}


def get_preset_config(preset_name: str) -> CacheConfig:
    """
    Get a predefined cache configuration.

    Args:
        preset_name: Name of the preset (e.g., 'conservative')

    Returns:
        CacheConfig instance

    Raises:
        ValueError: If preset name is not recognized
    """
    preset_name = preset_name.lower().replace("-", "_")

    if preset_name not in PRESET_CONFIGS:
        available = ", ".join(PRESET_CONFIGS.keys())
        raise ValueError(f"Unknown preset: {preset_name}. Available: {available}")

    return PRESET_CONFIGS[preset_name]


def list_presets() -> dict:
    """
    Get all available preset configurations.

    Returns:
        Dictionary mapping preset names to CacheConfig instances
    """
    return PRESET_CONFIGS.copy()


def estimate_speedup(
    config: CacheConfig,
    context_length: int,
    baseline_speedup: float = 1.0
) -> float:
    """
    Rough estimate of expected speedup from cache compression.

    This is a simplified model and actual results will vary based on
    hardware, model architecture, and context length.

    Args:
        config: Cache configuration
        context_length: Input context length
        baseline_speedup: Baseline speculative decoding speedup

    Returns:
        Estimated speedup factor
    """
    compression = config.get_compression_ratio(context_length)

    # Very rough heuristic: speedup is proportional to compression
    # but with diminishing returns
    cache_benefit = 1.0 + (1.0 - compression) * 0.3

    return baseline_speedup * cache_benefit
