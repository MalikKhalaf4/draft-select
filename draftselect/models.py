"""
Model loading and management for DraftSelect benchmarking.
"""

import torch
from dataclasses import dataclass
from typing import Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.backends.cuda import sdp_kernel


@dataclass
class ModelConfig:
    """Configuration for model loading."""
    target_model_id: str = "meta-llama/Llama-2-7b-chat-hf"
    draft_model_id: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    device: str = "cuda"
    dtype: torch.dtype = torch.float16
    attn_implementation: str = "sdpa"
    use_flash: bool = True
    use_mem_efficient: bool = True
    use_math: bool = True


class ModelManager:
    """Manage loading and configuration of target and draft models."""

    def __init__(self, config: Optional[ModelConfig] = None):
        """
        Initialize model manager.

        Args:
            config: Model configuration, uses defaults if None
        """
        self.config = config or ModelConfig()
        self.target_model = None
        self.draft_model = None
        self.tokenizer = None

    def load_models(self) -> Tuple[any, any, any]:
        """
        Load target model, draft model, and tokenizer.

        Returns:
            Tuple of (target_model, draft_model, tokenizer)

        Raises:
            RuntimeError: If models fail to load
        """
        print("=" * 70)
        print("Loading models for DraftSelect benchmarking")
        print("=" * 70)

        # Enable PyTorch SDPA kernels
        sdp_kernel(
            enable_flash=self.config.use_flash,
            enable_mem_efficient=self.config.use_mem_efficient,
            enable_math=self.config.use_math
        )

        # Load tokenizer
        print(f"\n📚 Loading tokenizer from {self.config.target_model_id}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.target_model_id)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load target model
        print(f"\n🎯 Loading target model: {self.config.target_model_id}")
        print(f"   Device: {self.config.device}")
        print(f"   Dtype: {self.config.dtype}")
        print(f"   Attention: {self.config.attn_implementation}")

        try:
            self.target_model = AutoModelForCausalLM.from_pretrained(
                self.config.target_model_id,
                torch_dtype=self.config.dtype,
                device_map=self.config.device,
                attn_implementation=self.config.attn_implementation
            ).eval()
            print(f"   ✓ Target model loaded successfully")
        except Exception as e:
            raise RuntimeError(f"Failed to load target model: {e}")

        # Load draft model
        print(f"\n📝 Loading draft model: {self.config.draft_model_id}")
        try:
            self.draft_model = AutoModelForCausalLM.from_pretrained(
                self.config.draft_model_id,
                torch_dtype=self.config.dtype,
                device_map=self.config.device,
                attn_implementation=self.config.attn_implementation
            ).eval()
            print(f"   ✓ Draft model loaded successfully")
            print(f"   Layers: {len(self.draft_model.model.layers)}")
        except Exception as e:
            raise RuntimeError(f"Failed to load draft model: {e}")

        # Calculate and report size ratio
        target_params = sum(p.numel() for p in self.target_model.parameters())
        draft_params = sum(p.numel() for p in self.draft_model.parameters())
        ratio = target_params / draft_params

        print(f"\n📊 Model Statistics:")
        print(f"   Target parameters: {target_params / 1e9:.2f}B")
        print(f"   Draft parameters: {draft_params / 1e9:.2f}B")
        print(f"   Size ratio: {ratio:.1f}:1")

        print("\n" + "=" * 70)
        print("✓ All models loaded successfully")
        print("=" * 70 + "\n")

        return self.target_model, self.draft_model, self.tokenizer

    @staticmethod
    def get_model_memory_usage(model) -> dict:
        """
        Get memory usage statistics for a model.

        Args:
            model: PyTorch model

        Returns:
            Dictionary with memory statistics in GB
        """
        if not torch.cuda.is_available():
            return {"error": "CUDA not available"}

        param_size = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 3)
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers()) / (1024 ** 3)

        return {
            "parameters_gb": param_size,
            "buffers_gb": buffer_size,
            "total_gb": param_size + buffer_size,
            "cuda_allocated_gb": torch.cuda.memory_allocated() / (1024 ** 3),
            "cuda_reserved_gb": torch.cuda.memory_reserved() / (1024 ** 3),
        }

    def get_memory_stats(self) -> dict:
        """
        Get memory statistics for both models.

        Returns:
            Dictionary with memory stats for target, draft, and total
        """
        stats = {}

        if self.target_model:
            stats["target"] = self.get_model_memory_usage(self.target_model)

        if self.draft_model:
            stats["draft"] = self.get_model_memory_usage(self.draft_model)

        if torch.cuda.is_available():
            stats["gpu_total"] = {
                "allocated_gb": torch.cuda.memory_allocated() / (1024 ** 3),
                "reserved_gb": torch.cuda.memory_reserved() / (1024 ** 3),
                "max_allocated_gb": torch.cuda.max_memory_allocated() / (1024 ** 3),
            }

        return stats

    def clear_cache(self):
        """Clear CUDA cache and reset peak memory stats."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def unload_models(self):
        """Unload models and free GPU memory."""
        if self.target_model is not None:
            del self.target_model
            self.target_model = None

        if self.draft_model is not None:
            del self.draft_model
            self.draft_model = None

        self.clear_cache()
        print("✓ Models unloaded and memory cleared")
