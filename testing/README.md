# Testing Scripts

This folder contains all testing and benchmarking scripts for the AI Image Generator system.

## Files Overview

### Performance & Benchmarking Scripts
- **`performance_test.py`** - 5 generations with different seeds for performance testing
- **`speed_test_benchmark.py`** - Comprehensive benchmark with multiple configurations
- **`stability_test.py`** - Stability testing with multiple generations

### Alternative Production Scripts (Testing Variants)
- **`production_generate_fastest.py`** - Fastest configuration attempt
- **`production_generate_ultra.py`** - Ultra optimizations attempt
- **`production_generate_winner.py`** - Benchmark winner configuration
- **`production_generate_quality.py`** - High quality focused configuration

### Utility Scripts
- **`create_test_mask.py`** - Create test masks for inpainting

## Usage

All scripts in this folder should be run from the virtual environment:

```bash
cd env/rtx5060_fixed_env/Scripts
.\activate
python.exe ../../core/testing/[script_name].py [parameters]
```

## Core Scripts Location

The core production scripts are located in `../scripts/`:
- `production_generate_optimal.py` - Main production script
- `batch_generate.py` - Batch generation
- `enhanced_generate.py` - Enhanced generation with multiple modes
- `generate.py` - Basic generation script

## Purpose

These testing scripts were used during development to:
- Test different configurations and optimizations
- Benchmark performance
- Validate stability
- Compare different approaches

The results from these tests helped identify the optimal configuration now used in `production_generate_optimal.py`.
