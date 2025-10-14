#!/usr/bin/env python3
"""
DraftSelect Benchmark Runner

Command-line interface for running DraftSelect benchmarks across
different configurations and prompt lengths.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Dict

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from draftselect import (
    ModelManager, ModelConfig,
    PromptLoader,
    Benchmarker,
    CacheConfig,
    get_preset_config,
    list_presets
)
from draftselect.decoding import GenerationConfig
from draftselect.plotting import plot_results


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="DraftSelect: Benchmark speculative decoding with KV cache selection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run baseline only
  python run_benchmark.py --mode baseline

  # Full sweep with all presets
  python run_benchmark.py --mode full --generate-plots

  # Single preset configuration
  python run_benchmark.py --mode single --preset very_conservative

  # Custom configuration
  python run_benchmark.py --mode single --top-k 32 --n-init 8 --n-local 128

  # Custom prompts from directory
  python run_benchmark.py --mode full --prompt-dir /path/to/prompts \\
      --prompt-files prompt1.txt prompt2.txt

  # Auto-discover prompts
  python run_benchmark.py --mode baseline --prompt-dir /path/to/prompts --auto-discover
        """
    )

    # Mode selection
    parser.add_argument(
        "--mode",
        type=str,
        choices=["baseline", "single", "full", "sweep"],
        default="baseline",
        help="Benchmark mode: baseline (no DraftSelect), single (one config), full (all presets), sweep (custom ranges)"
    )

    # Prompt selection
    parser.add_argument(
        "--prompt-dir",
        type=str,
        default=None,
        help="Directory containing prompt files (default: ./prompts/)"
    )

    parser.add_argument(
        "--prompt-files",
        type=str,
        nargs="+",
        default=None,
        help="Specific prompt files to use (space-separated)"
    )

    parser.add_argument(
        "--prompt-file",
        type=str,
        default=None,
        help="Single prompt file (for single mode)"
    )

    parser.add_argument(
        "--auto-discover",
        action="store_true",
        help="Auto-discover all .txt files in prompt directory"
    )

    # Configuration
    parser.add_argument(
        "--preset",
        type=str,
        choices=list(list_presets().keys()),
        default=None,
        help="Use a predefined configuration preset"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of middle tokens to select (overrides preset)"
    )

    parser.add_argument(
        "--n-init",
        type=int,
        default=None,
        help="Number of initial tokens to keep (overrides preset)"
    )

    parser.add_argument(
        "--n-local",
        type=int,
        default=None,
        help="Number of recent tokens to keep (overrides preset)"
    )

    # Generation settings
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum number of tokens to generate (default: 512)"
    )

    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Use sampling instead of greedy decoding"
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (default: 1.0)"
    )

    # Output settings
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./results",
        help="Directory to save results (default: ./results)"
    )

    parser.add_argument(
        "--generate-plots",
        action="store_true",
        help="Generate visualization plots"
    )

    parser.add_argument(
        "--save-json",
        action="store_true",
        help="Save results as JSON"
    )

    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Save results as CSV"
    )

    parser.add_argument(
        "--save-markdown",
        action="store_true",
        help="Save results summary as Markdown"
    )

    # Model settings
    parser.add_argument(
        "--target-model",
        type=str,
        default="meta-llama/Llama-2-7b-chat-hf",
        help="Target model ID"
    )

    parser.add_argument(
        "--draft-model",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Draft model ID"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (default: cuda)"
    )

    # Other
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Print detailed progress (default: True)"
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output"
    )

    return parser.parse_args()


def get_prompts(args, tokenizer):
    """Load prompts based on arguments."""
    loader = PromptLoader(tokenizer=tokenizer)

    # Determine prompt directory
    if args.prompt_dir:
        prompt_dir = Path(args.prompt_dir)
    else:
        prompt_dir = Path(__file__).parent / "prompts"

    if not prompt_dir.exists():
        print(f"Error: Prompt directory not found: {prompt_dir}")
        sys.exit(1)

    # Determine which files to load
    if args.prompt_file:
        # Single file mode
        prompt_files = [args.prompt_file]
    elif args.prompt_files:
        # Specific files
        prompt_files = args.prompt_files
    elif args.auto_discover:
        # Auto-discover
        prompt_files = loader.discover_prompts(str(prompt_dir))
        if not prompt_files:
            print(f"Error: No .txt files found in {prompt_dir}")
            sys.exit(1)
        print(f"Auto-discovered {len(prompt_files)} prompt files")
    else:
        # Default: use all files with metadata
        try:
            metadata = loader.load_metadata(str(prompt_dir))
            prompt_files = list(metadata.keys())
        except:
            # Fallback to discovery
            prompt_files = loader.discover_prompts(str(prompt_dir))

    if not prompt_files:
        print("Error: No prompt files specified")
        print("Use --prompt-files, --prompt-file, or --auto-discover")
        sys.exit(1)

    # Load prompts
    try:
        prompts = loader.load_with_metadata(str(prompt_dir), prompt_files)
    except Exception as e:
        print(f"Error loading prompts: {e}")
        sys.exit(1)

    if not prompts:
        print("Error: No prompts loaded successfully")
        sys.exit(1)

    # Validate
    valid, errors = loader.validate_prompts(prompts)
    if not valid:
        print("Warning: Some prompts failed validation:")
        for error in errors:
            print(f"  - {error}")

    return prompts


def get_cache_config(args) -> CacheConfig:
    """Get cache configuration from arguments."""
    # Custom parameters take precedence
    if args.top_k is not None or args.n_init is not None or args.n_local is not None:
        return CacheConfig(
            top_k=args.top_k or 64,
            n_init=args.n_init or 16,
            n_local=args.n_local or 256
        )

    # Use preset
    if args.preset:
        return get_preset_config(args.preset)

    # Default to very_conservative
    return get_preset_config("very_conservative")


def get_all_configs() -> Dict[str, CacheConfig]:
    """Get all preset configurations."""
    return list_presets()


def main():
    """Main entry point."""
    args = parse_args()

    verbose = args.verbose and not args.quiet

    if verbose:
        print("\n" + "=" * 70)
        print("DRAFTSELECT BENCHMARK")
        print("=" * 70)
        print(f"Mode: {args.mode}")
        print(f"Output directory: {args.output_dir}")
        print("=" * 70 + "\n")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load models
    model_config = ModelConfig(
        target_model_id=args.target_model,
        draft_model_id=args.draft_model,
        device=args.device
    )
    model_manager = ModelManager(model_config)

    try:
        target_model, draft_model, tokenizer = model_manager.load_models()
    except Exception as e:
        print(f"Error loading models: {e}")
        sys.exit(1)

    # Load prompts
    prompts = get_prompts(args, tokenizer)

    if verbose:
        print(f"\nLoaded {len(prompts)} prompts:")
        for name, info in prompts.items():
            tokens = info.token_count or "?"
            print(f"  - {name}: {tokens} tokens")
        print()

    # Setup generation config
    gen_config = GenerationConfig(
        max_new_tokens=args.max_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        pad_token_id=tokenizer.eos_token_id
    )

    # Create benchmarker
    benchmarker = Benchmarker(
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        generation_config=gen_config
    )

    # Run benchmarks based on mode
    if args.mode == "baseline":
        results = benchmarker.run_baseline(prompts, verbose=verbose)

    elif args.mode == "single":
        cache_config = get_cache_config(args)
        config_name = args.preset or "custom"

        # Run baseline first
        benchmarker.run_baseline(prompts, verbose=verbose)

        # Run with config
        results = benchmarker.run_with_config(
            prompts, cache_config, config_name, verbose=verbose
        )

    elif args.mode == "full":
        configs = get_all_configs()
        results = benchmarker.run_full_sweep(prompts, configs, verbose=verbose)

    elif args.mode == "sweep":
        print("Error: sweep mode not yet implemented")
        print("Use --mode full for all presets, or --mode single with custom params")
        sys.exit(1)

    else:
        print(f"Error: Unknown mode: {args.mode}")
        sys.exit(1)

    # Save results
    if args.save_json or (not args.save_csv and not args.save_markdown):
        benchmarker.save_results(output_dir / "results.json", format="json")

    if args.save_csv:
        benchmarker.save_results(output_dir / "results.csv", format="csv")

    if args.save_markdown:
        summary = benchmarker.generate_summary()
        summary_path = output_dir / "summary.md"
        with open(summary_path, 'w') as f:
            f.write(summary)
        print(f"✓ Summary saved to: {summary_path}")

    # Generate plots
    if args.generate_plots:
        plots_dir = output_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        plot_results(benchmarker.results, str(plots_dir))

    if verbose:
        print("\n" + "=" * 70)
        print("BENCHMARK COMPLETE")
        print("=" * 70)
        print(f"Total results: {len(benchmarker.results)}")
        print(f"Results saved to: {output_dir}")
        print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
