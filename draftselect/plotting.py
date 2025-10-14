"""
Plotting and visualization utilities for DraftSelect benchmarks.

Adapted from plot_analysis_final.py
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List, Dict
from collections import defaultdict

from .benchmark import BenchmarkResult


plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11


class BenchmarkPlotter:
    """Generate plots from benchmark results."""

    def __init__(self, results: List[BenchmarkResult], output_dir: str = "."):
        """
        Initialize plotter.

        Args:
            results: List of benchmark results
            output_dir: Directory to save plots
        """
        self.results = results
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Organize results
        self.by_prompt = self._group_by_prompt()
        self.by_config = self._group_by_config()

    def _group_by_prompt(self) -> Dict[str, List[BenchmarkResult]]:
        """Group results by prompt name."""
        grouped = defaultdict(list)
        for result in self.results:
            grouped[result.prompt_name].append(result)
        return dict(grouped)

    def _group_by_config(self) -> Dict[str, List[BenchmarkResult]]:
        """Group results by configuration name."""
        grouped = defaultdict(list)
        for result in self.results:
            grouped[result.config_name].append(result)
        return dict(grouped)

    def plot_baseline_comparison(self):
        """Plot target-only vs baseline speculative decoding."""
        fig, ax = plt.subplots(figsize=(10, 6))

        prompts = sorted(self.by_prompt.keys())
        x = np.arange(len(prompts))
        width = 0.35

        target_only = []
        spec_baseline = []

        for prompt in prompts:
            results = self.by_prompt[prompt]
            target = next((r for r in results if r.config_name == "target_only"), None)
            spec = next((r for r in results if r.config_name == "baseline_speculative"), None)

            target_only.append(target.tokens_per_second if target else 0)
            spec_baseline.append(spec.tokens_per_second if spec else 0)

        bars1 = ax.bar(x - width/2, target_only, width, label='Target-Only', alpha=0.85)
        bars2 = ax.bar(x + width/2, spec_baseline, width,
                       label='Speculative Decoding (Baseline)', alpha=0.85)

        ax.set_xlabel('Prompt', fontsize=12, fontweight='bold')
        ax.set_ylabel('Throughput (tokens/sec)', fontsize=12, fontweight='bold')
        ax.set_title('Target-Only vs Baseline Speculative Decoding',
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(prompts, rotation=45, ha='right')
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)

        # Add value labels
        for bars in (bars1, bars2):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., h, f'{h:.1f}',
                            ha='center', va='bottom', fontsize=10)

        plt.tight_layout()
        output_path = self.output_dir / 'baseline_comparison.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'✓ Saved: {output_path}')

    def plot_config_comparison(self):
        """Plot DraftSelect configurations vs baseline."""
        fig, ax = plt.subplots(figsize=(14, 8))

        prompts = sorted(self.by_prompt.keys())
        x = np.arange(len(prompts))

        # Get all DraftSelect configs (exclude baselines)
        configs = [name for name in self.by_config.keys()
                   if name not in ['target_only', 'baseline_speculative']]

        # Plot baseline as a line
        baseline_values = []
        for prompt in prompts:
            results = self.by_prompt[prompt]
            spec = next((r for r in results if r.config_name == "baseline_speculative"), None)
            baseline_values.append(spec.tokens_per_second if spec else 0)

        ax.plot(x, baseline_values, linestyle='--', linewidth=2.5, marker='o',
                markersize=8, label='Baseline Speculative', zorder=10, color='red')

        # Plot each config as bars
        width = 0.8 / len(configs) if configs else 0.1
        for i, config_name in enumerate(configs):
            values = []
            for prompt in prompts:
                results = self.by_prompt[prompt]
                result = next((r for r in results if r.config_name == config_name), None)
                values.append(result.tokens_per_second if result else 0)

            offset = (i - len(configs)/2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=config_name, alpha=0.85)

            # Add labels
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., h, f'{h:.1f}',
                            ha='center', va='bottom', fontsize=7)

        ax.set_xlabel('Prompt', fontsize=12, fontweight='bold')
        ax.set_ylabel('Throughput (tokens/sec)', fontsize=12, fontweight='bold')
        ax.set_title('DraftSelect Performance vs Baseline',
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(prompts, rotation=45, ha='right')
        ax.legend(loc='upper right', fontsize=9, ncol=2)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        output_path = self.output_dir / 'config_comparison.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'✓ Saved: {output_path}')

    def plot_speedup_analysis(self):
        """Plot speedup percentages for each configuration."""
        fig, ax = plt.subplots(figsize=(12, 7))

        prompts = sorted(self.by_prompt.keys())
        x = np.arange(len(prompts))

        configs = [name for name in self.by_config.keys()
                   if name not in ['target_only', 'baseline_speculative']]

        width = 0.8 / len(configs) if configs else 0.1

        for i, config_name in enumerate(configs):
            speedups = []
            for prompt in prompts:
                results = self.by_prompt[prompt]
                result = next((r for r in results if r.config_name == config_name), None)
                speedups.append(result.improvement_percent if result and result.improvement_percent else 0)

            offset = (i - len(configs)/2 + 0.5) * width
            colors = ['tab:green' if s >= 0 else 'tab:red' for s in speedups]
            bars = ax.bar(x + offset, speedups, width, label=config_name,
                          alpha=0.85, color=colors)

            # Add labels
            for bar, sp in zip(bars, speedups):
                h = bar.get_height()
                if abs(h) > 0.5:
                    ax.text(bar.get_x() + bar.get_width()/2.,
                            h + (1 if h >= 0 else -1),
                            f'{sp:+.1f}%',
                            ha='center', va='bottom' if h >= 0 else 'top',
                            fontsize=8)

        ax.axhline(y=0, color='black', linewidth=1, alpha=0.6)
        ax.set_xlabel('Prompt', fontsize=12, fontweight='bold')
        ax.set_ylabel('Improvement over Baseline (%)', fontsize=12, fontweight='bold')
        ax.set_title('DraftSelect Speedup Analysis',
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(prompts, rotation=45, ha='right')
        ax.legend(loc='best', fontsize=9)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        output_path = self.output_dir / 'speedup_analysis.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'✓ Saved: {output_path}')

    def plot_degradation_curves(self):
        """Plot throughput degradation across context lengths."""
        fig, ax = plt.subplots(figsize=(12, 7))

        # Group by config and sort by prompt tokens
        configs = sorted(self.by_config.keys())

        for config_name in configs:
            results = sorted(self.by_config[config_name],
                             key=lambda x: x.prompt_tokens)

            if len(results) < 2:
                continue

            prompt_lengths = [r.prompt_tokens for r in results]
            throughputs = [r.tokens_per_second for r in results]

            linestyle = '--' if 'baseline' in config_name or 'target' in config_name else '-'
            linewidth = 2.5 if 'baseline' in config_name else 2
            ax.plot(prompt_lengths, throughputs, linewidth=linewidth,
                    marker='o', markersize=7, label=config_name,
                    linestyle=linestyle, alpha=0.9)

        ax.set_xlabel('Prompt Length (tokens)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Throughput (tokens/sec)', fontsize=12, fontweight='bold')
        ax.set_title('Performance Degradation Across Context Lengths',
                     fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', fontsize=9, ncol=2)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        output_path = self.output_dir / 'degradation_curves.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'✓ Saved: {output_path}')

    def generate_all_plots(self):
        """Generate all available plots."""
        print("\n" + "=" * 70)
        print("GENERATING PLOTS")
        print("=" * 70)

        self.plot_baseline_comparison()
        self.plot_config_comparison()
        self.plot_speedup_analysis()
        self.plot_degradation_curves()

        print("=" * 70)
        print(f"✓ All plots saved to: {self.output_dir}")
        print("=" * 70 + "\n")


def plot_results(results: List[BenchmarkResult], output_dir: str = "."):
    """
    Convenience function to generate all plots.

    Args:
        results: List of benchmark results
        output_dir: Directory to save plots
    """
    plotter = BenchmarkPlotter(results, output_dir)
    plotter.generate_all_plots()
