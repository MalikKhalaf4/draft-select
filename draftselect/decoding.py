"""
Speculative decoding utilities for benchmarking.
"""

import time
import torch
from typing import Optional, Dict, Tuple
from dataclasses import dataclass


@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_new_tokens: int = 512
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    use_cache: bool = True
    num_assistant_tokens: Optional[int] = None
    pad_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None


class DecodingBenchmark:
    """Benchmark different decoding strategies."""

    def __init__(self, target_model, draft_model, tokenizer):
        """
        Initialize decoding benchmark.

        Args:
            target_model: Target (verifier) model
            draft_model: Draft (proposal) model
            tokenizer: Tokenizer
        """
        self.target_model = target_model
        self.draft_model = draft_model
        self.tokenizer = tokenizer

    def generate_target_only(
        self,
        prompt: str,
        config: GenerationConfig
    ) -> Tuple[str, Dict[str, float]]:
        """
        Generate using target model only (baseline).

        Args:
            prompt: Input prompt
            config: Generation configuration

        Returns:
            Tuple of (generated_text, metrics_dict)
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.target_model.device)
        prompt_length = inputs['input_ids'].shape[1]

        # Warm up
        with torch.inference_mode():
            _ = self.target_model.generate(
                **inputs,
                max_new_tokens=min(10, config.max_new_tokens),
                do_sample=config.do_sample,
                use_cache=config.use_cache,
                pad_token_id=config.pad_token_id or self.tokenizer.eos_token_id
            )

        torch.cuda.synchronize()
        start_time = time.time()

        with torch.inference_mode():
            output_ids = self.target_model.generate(
                **inputs,
                max_new_tokens=config.max_new_tokens,
                do_sample=config.do_sample,
                temperature=config.temperature,
                top_p=config.top_p,
                use_cache=config.use_cache,
                pad_token_id=config.pad_token_id or self.tokenizer.eos_token_id,
                eos_token_id=config.eos_token_id
            )

        torch.cuda.synchronize()
        end_time = time.time()

        generated_text = self.tokenizer.decode(
            output_ids[0][prompt_length:],
            skip_special_tokens=True
        )

        metrics = {
            "prompt_tokens": prompt_length,
            "generated_tokens": output_ids.shape[1] - prompt_length,
            "total_tokens": output_ids.shape[1],
            "generation_time": end_time - start_time,
            "tokens_per_second": (output_ids.shape[1] - prompt_length) / (end_time - start_time)
        }

        return generated_text, metrics

    def generate_speculative(
        self,
        prompt: str,
        config: GenerationConfig,
        use_draft_select: bool = False
    ) -> Tuple[str, Dict[str, float]]:
        """
        Generate using speculative decoding.

        Args:
            prompt: Input prompt
            config: Generation configuration
            use_draft_select: Whether DraftSelect is active on draft model

        Returns:
            Tuple of (generated_text, metrics_dict)
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.target_model.device)
        prompt_length = inputs['input_ids'].shape[1]

        # Warm up
        with torch.inference_mode():
            _ = self.target_model.generate(
                **inputs,
                max_new_tokens=min(10, config.max_new_tokens),
                do_sample=config.do_sample,
                use_cache=config.use_cache,
                assistant_model=self.draft_model,
                pad_token_id=config.pad_token_id or self.tokenizer.eos_token_id
            )

        torch.cuda.synchronize()
        start_time = time.time()

        # Generate with speculative decoding
        gen_kwargs = {
            "max_new_tokens": config.max_new_tokens,
            "do_sample": config.do_sample,
            "temperature": config.temperature if config.do_sample else None,
            "top_p": config.top_p if config.do_sample else None,
            "use_cache": config.use_cache,
            "assistant_model": self.draft_model,
            "pad_token_id": config.pad_token_id or self.tokenizer.eos_token_id,
            "eos_token_id": config.eos_token_id
        }

        if config.num_assistant_tokens is not None:
            gen_kwargs["num_assistant_tokens"] = config.num_assistant_tokens

        with torch.inference_mode():
            output_ids = self.target_model.generate(**inputs, **gen_kwargs)

        torch.cuda.synchronize()
        end_time = time.time()

        generated_text = self.tokenizer.decode(
            output_ids[0][prompt_length:],
            skip_special_tokens=True
        )

        metrics = {
            "prompt_tokens": prompt_length,
            "generated_tokens": output_ids.shape[1] - prompt_length,
            "total_tokens": output_ids.shape[1],
            "generation_time": end_time - start_time,
            "tokens_per_second": (output_ids.shape[1] - prompt_length) / (end_time - start_time),
            "draft_select_enabled": use_draft_select
        }

        return generated_text, metrics

    def compare_outputs(
        self,
        target_only_text: str,
        speculative_text: str
    ) -> Dict[str, any]:
        """
        Compare outputs from different decoding strategies.

        Args:
            target_only_text: Text from target-only generation
            speculative_text: Text from speculative generation

        Returns:
            Dictionary with comparison metrics
        """
        # Tokenize both outputs
        target_tokens = self.tokenizer.encode(target_only_text)
        spec_tokens = self.tokenizer.encode(speculative_text)

        # Find common prefix length
        common_prefix = 0
        for t1, t2 in zip(target_tokens, spec_tokens):
            if t1 == t2:
                common_prefix += 1
            else:
                break

        return {
            "target_length": len(target_tokens),
            "speculative_length": len(spec_tokens),
            "common_prefix_tokens": common_prefix,
            "match_ratio": common_prefix / max(len(target_tokens), len(spec_tokens)),
            "exact_match": target_tokens == spec_tokens
        }
