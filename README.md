# DraftSelect

> Training-free KV cache selection for improved speculative decoding with draft models

DraftSelect is a Python framework for benchmarking selective KV cache retention strategies in speculative decoding. By intelligently selecting which cached tokens to retain during draft model inference, DraftSelect can improve throughput while maintaining generation quality.

## What is DraftSelect?

Speculative decoding uses a small "draft" model to propose multiple tokens, which are then verified by a larger "target" model in parallel. This can accelerate inference, but the draft model still processes the full KV cache, which becomes a bottleneck for long contexts.

**DraftSelect addresses this by:**
- Selecting only the most important KV cache tokens during draft generation
- Retaining initial tokens (system prompts), recent tokens (recency bias), and high-importance middle tokens
- Reducing memory bandwidth and computation in the draft model
- Maintaining compatibility with standard HuggingFace Transformers

**Key characteristics:**
- **Training-free**: No model fine-tuning required
- **Model-agnostic**: Works with any HuggingFace causal LM
- **Configurable**: Six preset configurations from aggressive to conservative
- **Python-based**: Easy to integrate and modify (though not as fast as optimized kernels)

## How It Works

DraftSelect uses a three-region token selection strategy:

```
[Initial tokens] + [Selected middle tokens] + [Recent tokens]
     n_init              top_k                    n_local
```

1. **Initial tokens (`n_init`)**: Always keep the first N tokens (system prompt, instructions)
2. **Selected middle tokens (`top_k`)**: Select K most important tokens from the middle via attention scoring
3. **Recent tokens (`n_local`)**: Always keep the most recent N tokens (recency bias)

This creates a "sliding window with importance-based middle selection" that adapts to each context.

## Installation

```bash
# Clone the repository
cd final_version

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import draftselect; print(draftselect.__version__)"
```

**Requirements:**
- Python 3.8+
- PyTorch 2.0+
- Transformers 4.35+
- CUDA-capable GPU (for benchmarking)

## Quick Start

### 1. Run Baseline Benchmark

Compare target-only inference vs baseline speculative decoding:

```bash
python run_benchmark.py --mode baseline
```

### 2. Test a Single Configuration

Use the recommended "Very Conservative" preset:

```bash
python run_benchmark.py --mode single --preset very_conservative --generate-plots
```

### 3. Full Configuration Sweep

Test all six presets across all prompts:

```bash
python run_benchmark.py --mode full --generate-plots --save-markdown
```

Results will be saved to `./results/` with plots and summary.

## Usage

### Command-Line Interface

```bash
python run_benchmark.py [OPTIONS]
```

**Common Options:**

| Option | Description | Example |
|--------|-------------|---------|
| `--mode` | Benchmark mode: `baseline`, `single`, `full` | `--mode full` |
| `--preset` | Use a predefined config | `--preset conservative` |
| `--prompt-files` | Specific prompts to test | `--prompt-files short_5k.txt long_20k.txt` |
| `--prompt-dir` | Custom prompt directory | `--prompt-dir /path/to/prompts` |
| `--generate-plots` | Generate visualization plots | (flag) |
| `--max-tokens` | Tokens to generate | `--max-tokens 512` |
| `--output-dir` | Where to save results | `--output-dir ./my_results` |

### Custom Prompts

**Option 1: Specify directory and files**
```bash
python run_benchmark.py --mode full \
    --prompt-dir /data/my_prompts \
    --prompt-files prompt1.txt prompt2.txt prompt3.txt
```

**Option 2: Auto-discover all .txt files**
```bash
python run_benchmark.py --mode baseline \
    --prompt-dir /data/my_prompts \
    --auto-discover
```

**Option 3: Single prompt file**
```bash
python run_benchmark.py --mode single --preset moderate \
    --prompt-file /path/to/specific_prompt.txt
```

### Custom Configuration

Override preset parameters:

```bash
python run_benchmark.py --mode single \
    --top-k 32 \
    --n-init 8 \
    --n-local 128 \
    --prompt-files short_5k.txt
```

## Configuration Guide

Six preset configurations are available, based on empirical analysis:

| Preset | top_k | n_init | n_local | Compression | Use Case |
|--------|-------|--------|---------|-------------|----------|
| **very_conservative** ✅ | 64 | 16 | 256 | ~60% | **Recommended default** - Most robust, +12.3% avg improvement |
| conservative | 32 | 8 | 128 | ~75% | Production with moderate memory constraints |
| moderate | 16 | 4 | 64 | ~85% | General purpose, balanced |
| aggressive ⚠️ | 8 | 4 | 32 | ~92% | High risk, can degrade performance (-19% at 8.7K context) |
| testing | 4 | 4 | 4 | ~99% | Testing only, extreme compression |
| extreme | 128 | 32 | 512 | ~40% | Maximum quality, minimal compression |

### Choosing a Configuration

**For most use cases:** Start with `very_conservative`. It showed the best average performance (+12.3%) across all tested context lengths.

**If memory constrained:** Try `conservative` next. Avoid `aggressive` in production.

**For long contexts (>50K tokens):** Configuration choice matters less; all converge to similar performance.

## Performance Characteristics

### Key Findings from Analysis

Based on comprehensive benchmarking across 5K-55K token contexts:

**✅ What Works:**
- `very_conservative` config: +12.6% at 5K tokens, +12.3% average across all contexts
- Consistent improvements at extreme contexts: +25% at 54K tokens (all configs)
- Modest but reliable throughput gains over baseline speculative decoding

**⚠️ Limitations:**
- **Aggressive config can degrade**: -19% at medium contexts (8.7K tokens)
- **Absolute performance collapses at extreme contexts**: 3.5 tok/s at 54K (regardless of config)
- **Configuration becomes irrelevant beyond 50K tokens**: All settings converge to same performance

**🔍 Insights:**
- At extreme context lengths, attention computation dominates (not cache access)
- Configuration convergence suggests hitting fundamental architectural limits
- Model size ratio (6.4:1 for Llama-2-7B / TinyLlama-1.1B) is suboptimal; 2-3:1 recommended

### Limitations

**Implementation:**
- Python-based monkey-patching adds overhead
- Non-optimized backend (PyTorch SDPA, not Triton kernels)
- No batching support in current version

**Model Pairing:**
- Current defaults (7B target / 1.1B draft) have suboptimal 6.4:1 ratio
- Better pairing (e.g., 7B / 3B) would improve baseline speculative decoding

**Context Length:**
- Performance degrades significantly beyond 30-40K tokens
- Extreme contexts (>50K) hit fundamental scalability limits
- Cache selection alone cannot overcome O(n²) attention scaling

## Understanding Results

### Output Files

After running benchmarks, you'll find:

```
results/
├── results.json          # Raw benchmark data
├── results.csv           # Tabular format
├── summary.md            # Human-readable summary
└── plots/                # Visualizations
    ├── baseline_comparison.png
    ├── config_comparison.png
    ├── speedup_analysis.png
    └── degradation_curves.png
```

### Interpreting Metrics

**Throughput (tokens/sec):** Higher is better. This is your main metric.

**Improvement % vs Baseline:** Positive means DraftSelect improved over baseline speculative decoding. Note this is relative to *speculative decoding*, not target-only inference.

**Cache Compression:** Percentage of KV cache retained. Lower = more aggressive compression.

**Important:** Focus on absolute throughput, not just relative improvements. A +25% improvement at 2.8 tok/s baseline is only 3.5 tok/s absolute.