"""
Benchmarking suite for DraftSelect performance evaluation.
"""

import time
import json
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from datetime import datetime

import torch

from .cache_selection import CacheConfig, CacheSelector
from .decoding import DecodingBenchmark, GenerationConfig
from .prompts import PromptInfo


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""
    config_name: str
    prompt_name: str
    prompt_tokens: int
    cache_config: Optional[Dict] = None

    # Metrics
    generated_tokens: int = 0
    generation_time: float = 0.0
    tokens_per_second: float = 0.0

    # Baseline comparison
    baseline_tokens_per_second: Optional[float] = None
    speedup_vs_baseline: Optional[float] = None
    improvement_percent: Optional[float] = None

    # Metadata
    timestamp: str = ""
    gpu_memory_used_gb: Optional[float] = None

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()

        # Calculate speedup if baseline available
        if self.baseline_tokens_per_second and self.baseline_tokens_per_second > 0:
            self.speedup_vs_baseline = self.tokens_per_second / self.baseline_tokens_per_second
            self.improvement_percent = (self.speedup_vs_baseline - 1.0) * 100

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return asdict(self)


class Benchmarker:
    """Run comprehensive benchmarks on DraftSelect configurations."""

    def __init__(
        self,
        target_model,
        draft_model,
        tokenizer,
        generation_config: Optional[GenerationConfig] = None
    ):
        """
        Initialize benchmarker.

        Args:
            target_model: Target model
            draft_model: Draft model
            tokenizer: Tokenizer
            generation_config: Configuration for text generation
        """
        self.target_model = target_model
        self.draft_model = draft_model
        self.tokenizer = tokenizer
        self.generation_config = generation_config or GenerationConfig()
        self.decoder = DecodingBenchmark(target_model, draft_model, tokenizer)

        # Results storage
        self.results: List[BenchmarkResult] = []
        self.baseline_cache: Dict[str, float] = {}

    def run_baseline(
        self,
        prompts: Dict[str, PromptInfo],
        verbose: bool = True
    ) -> List[BenchmarkResult]:
        """
        Run baseline benchmarks (target-only and baseline speculative).

        Args:
            prompts: Dictionary of prompts to benchmark
            verbose: Whether to print progress

        Returns:
            List of benchmark results
        """
        results = []

        if verbose:
            print("\n" + "=" * 70)
            print("BASELINE BENCHMARKS")
            print("=" * 70)

        for prompt_name, prompt_info in prompts.items():
            if verbose:
                print(f"\n📊 Benchmarking: {prompt_name}")
                print(f"   Prompt tokens: {prompt_info.token_count}")

            # Target-only baseline
            if verbose:
                print(f"\n   [1/2] Target-only generation...")

            _, target_metrics = self.decoder.generate_target_only(
                prompt_info.content,
                self.generation_config
            )

            result_target = BenchmarkResult(
                config_name="target_only",
                prompt_name=prompt_name,
                prompt_tokens=target_metrics["prompt_tokens"],
                generated_tokens=target_metrics["generated_tokens"],
                generation_time=target_metrics["generation_time"],
                tokens_per_second=target_metrics["tokens_per_second"],
                gpu_memory_used_gb=self._get_gpu_memory_gb()
            )

            if verbose:
                print(f"      ✓ {result_target.tokens_per_second:.1f} tokens/sec")

            results.append(result_target)

            # Baseline speculative decoding
            if verbose:
                print(f"\n   [2/2] Baseline speculative decoding...")

            _, spec_metrics = self.decoder.generate_speculative(
                prompt_info.content,
                self.generation_config,
                use_draft_select=False
            )

            result_spec = BenchmarkResult(
                config_name="baseline_speculative",
                prompt_name=prompt_name,
                prompt_tokens=spec_metrics["prompt_tokens"],
                generated_tokens=spec_metrics["generated_tokens"],
                generation_time=spec_metrics["generation_time"],
                tokens_per_second=spec_metrics["tokens_per_second"],
                baseline_tokens_per_second=result_target.tokens_per_second,
                gpu_memory_used_gb=self._get_gpu_memory_gb()
            )

            if verbose:
                print(f"      ✓ {result_spec.tokens_per_second:.1f} tokens/sec "
                      f"({result_spec.improvement_percent:+.1f}%)")

            results.append(result_spec)

            # Cache baseline for later comparison
            self.baseline_cache[prompt_name] = result_spec.tokens_per_second

        self.results.extend(results)
        return results

    def run_with_config(
        self,
        prompts: Dict[str, PromptInfo],
        cache_config: CacheConfig,
        config_name: str,
        verbose: bool = True
    ) -> List[BenchmarkResult]:
        """
        Run benchmarks with a specific DraftSelect configuration.

        Args:
            prompts: Dictionary of prompts
            cache_config: Cache selection configuration
            config_name: Name for this configuration
            verbose: Whether to print progress

        Returns:
            List of benchmark results
        """
        results = []

        if verbose:
            print(f"\n" + "=" * 70)
            print(f"TESTING: {config_name.upper()}")
            print(f"=" * 70)
            print(f"Config: {cache_config}")

        # Install cache selector
        selector = CacheSelector(self.draft_model, cache_config)
        selector.install()

        try:
            for prompt_name, prompt_info in prompts.items():
                if verbose:
                    print(f"\n📊 Prompt: {prompt_name} ({prompt_info.token_count} tokens)")

                # Get baseline for comparison
                baseline_tps = self.baseline_cache.get(prompt_name)

                # Generate with DraftSelect
                _, metrics = self.decoder.generate_speculative(
                    prompt_info.content,
                    self.generation_config,
                    use_draft_select=True
                )

                # Calculate compression ratio
                compression = cache_config.get_compression_ratio(prompt_info.token_count)

                result = BenchmarkResult(
                    config_name=config_name,
                    prompt_name=prompt_name,
                    prompt_tokens=metrics["prompt_tokens"],
                    cache_config={
                        "top_k": cache_config.top_k,
                        "n_init": cache_config.n_init,
                        "n_local": cache_config.n_local,
                        "compression_ratio": compression
                    },
                    generated_tokens=metrics["generated_tokens"],
                    generation_time=metrics["generation_time"],
                    tokens_per_second=metrics["tokens_per_second"],
                    baseline_tokens_per_second=baseline_tps,
                    gpu_memory_used_gb=self._get_gpu_memory_gb()
                )

                if verbose:
                    improvement = result.improvement_percent or 0.0
                    print(f"   ✓ {result.tokens_per_second:.1f} tokens/sec "
                          f"({improvement:+.1f}% vs baseline)")
                    print(f"   Cache compression: {compression:.1%}")

                results.append(result)

        finally:
            # Always uninstall selector
            selector.uninstall()

        self.results.extend(results)
        return results

    def run_full_sweep(
        self,
        prompts: Dict[str, PromptInfo],
        configs: Dict[str, CacheConfig],
        verbose: bool = True
    ) -> List[BenchmarkResult]:
        """
        Run complete benchmark sweep across all configurations.

        Args:
            prompts: Dictionary of prompts
            configs: Dictionary of cache configurations to test
            verbose: Whether to print progress

        Returns:
            List of all benchmark results
        """
        if verbose:
            print("\n" + "=" * 70)
            print("DRAFTSELECT FULL BENCHMARK SWEEP")
            print("=" * 70)
            print(f"Prompts: {len(prompts)}")
            print(f"Configurations: {len(configs)}")
            print(f"Total runs: {len(prompts) * (2 + len(configs))}")
            print("=" * 70)

        # Run baselines first
        self.run_baseline(prompts, verbose=verbose)

        # Run each configuration
        for config_name, cache_config in configs.items():
            self.run_with_config(prompts, cache_config, config_name, verbose=verbose)

        if verbose:
            print(f"\n" + "=" * 70)
            print(f"✓ BENCHMARK COMPLETE")
            print(f"=" * 70)
            print(f"Total results: {len(self.results)}")

        return self.results

    def save_results(
        self,
        output_path: str,
        format: str = "json"
    ):
        """
        Save benchmark results to file.

        Args:
            output_path: Path to save results
            format: Output format ('json' or 'csv')
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "json":
            with open(output_path, 'w') as f:
                json.dump(
                    [r.to_dict() for r in self.results],
                    f,
                    indent=2
                )
        elif format == "csv":
            import csv
            with open(output_path, 'w', newline='') as f:
                if self.results:
                    writer = csv.DictWriter(f, fieldnames=self.results[0].to_dict().keys())
                    writer.writeheader()
                    for result in self.results:
                        writer.writerow(result.to_dict())
        else:
            raise ValueError(f"Unknown format: {format}")

        print(f"✓ Results saved to: {output_path}")

    def generate_summary(self) -> str:
        """
        Generate a markdown summary of results.

        Returns:
            Markdown-formatted summary string
        """
        lines = []
        lines.append("# DraftSelect Benchmark Results\n")
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        lines.append(f"Total runs: {len(self.results)}\n")

        # Group by prompt
        by_prompt = {}
        for result in self.results:
            if result.prompt_name not in by_prompt:
                by_prompt[result.prompt_name] = []
            by_prompt[result.prompt_name].append(result)

        for prompt_name, results in by_prompt.items():
            lines.append(f"\n## Prompt: {prompt_name}\n")
            lines.append("| Configuration | Throughput (tok/s) | vs Baseline | Cache Compression |\n")
            lines.append("|---------------|-------------------|-------------|-------------------|\n")

            for result in sorted(results, key=lambda x: x.tokens_per_second, reverse=True):
                improvement = f"{result.improvement_percent:+.1f}%" if result.improvement_percent else "N/A"
                compression = ""
                if result.cache_config:
                    compression = f"{result.cache_config.get('compression_ratio', 0):.1%}"

                lines.append(f"| {result.config_name} | {result.tokens_per_second:.1f} | {improvement} | {compression} |\n")

        return "".join(lines)

    def _get_gpu_memory_gb(self) -> Optional[float]:
        """Get current GPU memory usage in GB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024 ** 3)
        return None

    def clear_results(self):
        """Clear stored results."""
        self.results.clear()
        self.baseline_cache.clear()
