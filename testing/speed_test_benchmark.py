#!/usr/bin/env python3
"""
Speed Test Benchmark - Find the Winning Configuration
Test multiple configurations to find the fastest setup for RTX 5060 8GB
Target: Find configuration that achieves ~0.7s/step
"""

import torch
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
import time
import os
import gc
from datetime import datetime

class SpeedTestBenchmark:
    """Benchmark different configurations to find the fastest"""
    
    def __init__(self, model_path=None):
        self.model_path = model_path or "c:/Users/aless/Desktop/Generatore Immagini/models/checkpoints/waiIllustriousSDXL_v160.safetensors"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.results = []
        
    def test_configuration(self, config_name, config_params):
        """Test a specific configuration"""
        print(f"\n{'='*60}")
        print(f"TESTING: {config_name}")
        print(f"{'='*60}")
        
        try:
            # Clear cache
            torch.cuda.empty_cache()
            gc.collect()
            
            # Load pipeline with specific configuration
            print("Loading pipeline...")
            pipe = StableDiffusionXLPipeline.from_single_file(
                self.model_path,
                torch_dtype=torch.float16,
                use_safetensors=True,
                variant="fp16",
                **config_params.get('loading_params', {})
            )
            
            # Configure scheduler
            if config_params.get('scheduler_type') == 'basic':
                pipe.scheduler = DPMSolverMultistepScheduler()
            else:
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
            
            print(f"Scheduler: {type(pipe.scheduler).__name__}")
            
            # Apply optimizations
            print("Applying optimizations...")
            optimizations = config_params.get('optimizations', {})
            
            if optimizations.get('cpu_offload', False):
                pipe.enable_model_cpu_offload()
                print("   CPU offload enabled")
                
            if optimizations.get('vae_slicing', False):
                pipe.vae.enable_slicing()
                print("   VAE slicing enabled")
                
            if optimizations.get('vae_tiling', False):
                pipe.vae.enable_tiling()
                print("   VAE tiling enabled")
                
            if optimizations.get('attention_slicing', False):
                pipe.enable_attention_slicing()
                print("   Attention slicing enabled")
                
            # Try xformers
            try:
                pipe.enable_xformers_memory_efficient_attention()
                print("   XFormers enabled")
            except Exception:
                print("   XFormers not available")
            
            # Test generation
            print("Starting speed test...")
            test_prompt = "1girl, anime style, beautiful face"
            test_negative = "low quality, blurry"
            test_steps = 15
            test_seed = 42
            
            generator = torch.Generator().manual_seed(test_seed)
            
            start_time = time.time()
            
            with torch.inference_mode():
                result = pipe(
                    prompt=test_prompt,
                    negative_prompt=test_negative,
                    width=512,  # Test smaller for speed
                    height=512,
                    num_inference_steps=test_steps,
                    guidance_scale=7.5,
                    generator=generator,
                    num_images_per_prompt=1
                )
            
            generation_time = time.time() - start_time
            steps_per_second = test_steps / generation_time
            time_per_step = generation_time / test_steps
            
            # Memory info
            vram_used = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
            
            # Calculate 1024x1024 estimate
            estimated_1024_time = generation_time * 4  # Rough estimate: 4x pixels = 4x time
            
            # Store results
            result_data = {
                'config_name': config_name,
                'generation_time': generation_time,
                'steps_per_second': steps_per_second,
                'time_per_step': time_per_step,
                'vram_used': vram_used,
                'estimated_1024_time': estimated_1024_time,
                'config_params': config_params
            }
            
            self.results.append(result_data)
            
            print(f"\nRESULTS for {config_name}:")
            print(f"Time: {generation_time:.1f}s (512x512)")
            print(f"Speed: {steps_per_second:.2f} steps/second")
            print(f"Time per step: {time_per_step:.2f}s")
            print(f"VRAM: {vram_used:.1f}GB")
            print(f"Est. 1024x1024: {estimated_1024_time:.1f}s")
            
            # Clean up
            del pipe
            torch.cuda.empty_cache()
            gc.collect()
            
            return result_data
            
        except Exception as e:
            print(f"ERROR in {config_name}: {e}")
            return None
    
    def run_benchmark(self):
        """Run all test configurations"""
        print("Starting Speed Benchmark for RTX 5060 8GB")
        print(f"Model: {self.model_path}")
        print(f"Device: {self.device}")
        print(f"PyTorch: {torch.__version__}")
        
        # Define test configurations based on analysis
        configs = [
            {
                'name': 'ORIGINAL_WINNING_CONFIG',
                'params': {
                    'loading_params': {},  # No low_cpu_mem_usage
                    'scheduler_type': 'basic',
                    'optimizations': {
                        'cpu_offload': True,
                        'vae_slicing': True,
                        'vae_tiling': False,
                        'attention_slicing': False
                    }
                }
            },
            {
                'name': 'NO_LOW_CPU_MEM',
                'params': {
                    'loading_params': {},  # Remove low_cpu_mem_usage
                    'scheduler_type': 'from_config',
                    'optimizations': {
                        'cpu_offload': True,
                        'vae_slicing': True,
                        'vae_tiling': False,
                        'attention_slicing': False
                    }
                }
            },
            {
                'name': 'CPU_OFFLOAD_ONLY',
                'params': {
                    'loading_params': {},
                    'scheduler_type': 'basic',
                    'optimizations': {
                        'cpu_offload': True,
                        'vae_slicing': False,
                        'vae_tiling': False,
                        'attention_slicing': False
                    }
                }
            },
            {
                'name': 'MINIMAL_CONFIG',
                'params': {
                    'loading_params': {},
                    'scheduler_type': 'basic',
                    'optimizations': {
                        'cpu_offload': True,
                        'vae_slicing': False,
                        'vae_tiling': False,
                        'attention_slicing': False
                    }
                }
            },
            {
                'name': 'WITH_VAE_TILING',
                'params': {
                    'loading_params': {},
                    'scheduler_type': 'basic',
                    'optimizations': {
                        'cpu_offload': True,
                        'vae_slicing': True,
                        'vae_tiling': True,
                        'attention_slicing': False
                    }
                }
            },
            {
                'name': 'ATTENTION_SLICING_TEST',
                'params': {
                    'loading_params': {},
                    'scheduler_type': 'basic',
                    'optimizations': {
                        'cpu_offload': True,
                        'vae_slicing': True,
                        'vae_tiling': False,
                        'attention_slicing': True
                    }
                }
            }
        ]
        
        # Run all tests
        for config in configs:
            self.test_configuration(config['name'], config['params'])
            
            # Small delay between tests
            time.sleep(2)
        
        # Print final results
        self.print_summary()
    
    def print_summary(self):
        """Print benchmark summary with winner"""
        print(f"\n{'='*80}")
        print("BENCHMARK SUMMARY")
        print(f"{'='*80}")
        
        if not self.results:
            print("No successful tests!")
            return
        
        # Sort by time per step (fastest first)
        sorted_results = sorted(self.results, key=lambda x: x['time_per_step'])
        
        print(f"{'Config':<25} {'Time/Step':<12} {'Steps/Sec':<12} {'VRAM':<8} {'Est.1024':<12}")
        print("-" * 80)
        
        for i, result in enumerate(sorted_results):
            status = "WINNER" if i == 0 else f"#{i+1}"
            print(f"{result['config_name']:<25} {result['time_per_step']:<12.2f} {result['steps_per_second']:<12.2f} {result['vram_used']:<8.1f} {result['estimated_1024_time']:<12.1f}")
        
        winner = sorted_results[0]
        print(f"\nWINNER: {winner['config_name']}")
        print(f"Time per step: {winner['time_per_step']:.2f}s")
        print(f"Estimated 1024x1024: {winner['estimated_1024_time']:.1f}s")
        
        # Check if we achieved target
        if winner['time_per_step'] <= 0.8:
            print("TARGET ACHIEVED: ~0.7s/step! ")
        else:
            print(f"Target not achieved. Best: {winner['time_per_step']:.2f}s/step")
        
        return winner

def main():
    """Main benchmark function"""
    benchmark = SpeedTestBenchmark()
    benchmark.run_benchmark()

if __name__ == "__main__":
    main()
