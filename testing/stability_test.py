#!/usr/bin/env python3
"""
Stability Test - 5 Generations with Different Seeds
Test the updated main script with HIGH QUALITY configuration
"""

import torch
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
import time
import os
import gc
from datetime import datetime

class StabilityTest:
    """Test stability with multiple seeds"""
    
    def __init__(self, model_path=None):
        self.model_path = model_path or "c:/Users/aless/Desktop/Generatore Immagini/models/checkpoints/waiIllustriousSDXL_v160.safetensors"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.results = []
        
    def load_model(self):
        """Load model with HIGH QUALITY configuration (same as main script)"""
        print("=== Loading Model for Stability Test ===")
        print(f"Model: {self.model_path}")
        print(f"Device: {self.device}")
        print(f"PyTorch: {torch.__version__}")
        print("Configuration: HIGH QUALITY (main script)")
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        # Clear cache
        torch.cuda.empty_cache()
        gc.collect()
        
        # HIGH QUALITY CONFIGURATION (same as main script)
        print("Loading pipeline with HIGH QUALITY configuration...")
        self.pipe = StableDiffusionXLPipeline.from_single_file(
            self.model_path,
            torch_dtype=torch.float16,
            use_safetensors=True,
            variant="fp16",
            low_cpu_mem_usage=True,            # CHIAVE per qualità!
        )
        
        # Use from_config scheduler (HIGH QUALITY)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        
        # Apply optimizations
        print("Applying optimizations...")
        self.pipe.enable_model_cpu_offload()
        print("   CPU offload enabled")
        self.pipe.vae.enable_slicing()
        print("   VAE slicing enabled")
        
        try:
            self.pipe.enable_xformers_memory_efficient_attention()
            print("   XFormers enabled")
        except Exception:
            print("   XFormers not available")
        
        print("Model loaded successfully!")
        return True
    
    def test_generation(self, seed, test_num):
        """Test single generation"""
        print(f"\n--- Stability Test #{test_num} (Seed: {seed}) ---")
        
        test_prompt = "1girl, anime style, beautiful detailed face, colorful hair, masterpiece, best quality"
        test_negative = "low quality, blurry, bad anatomy, ugly, deformed"
        
        generator = torch.Generator().manual_seed(seed)
        
        start_time = time.time()
        
        try:
            with torch.inference_mode():
                result = self.pipe(
                    prompt=test_prompt,
                    negative_prompt=test_negative,
                    width=1024,
                    height=1024,
                    num_inference_steps=20,  # High quality steps
                    guidance_scale=7.5,
                    generator=generator,
                    num_images_per_prompt=1
                )
            
            generation_time = time.time() - start_time
            steps_per_second = 20 / generation_time
            time_per_step = generation_time / 20
            
            # Memory info
            vram_used = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
            
            # Save test image
            timestamp = int(datetime.now().timestamp())
            filename = f"stability_test_{test_num}_{seed}_{timestamp}.png"
            output_dir = "outputs/generated"
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, filename)
            result.images[0].save(output_path)
            
            result_data = {
                'test_num': test_num,
                'seed': seed,
                'generation_time': generation_time,
                'steps_per_second': steps_per_second,
                'time_per_step': time_per_step,
                'vram_used': vram_used,
                'output_path': output_path
            }
            
            self.results.append(result_data)
            
            print(f"Time: {generation_time:.1f}s")
            print(f"Speed: {steps_per_second:.2f} steps/second")
            print(f"Time per step: {time_per_step:.2f}s")
            print(f"VRAM: {vram_used:.1f}GB")
            print(f"Output: {output_path}")
            
            return result_data
            
        except Exception as e:
            print(f"ERROR in test {test_num}: {e}")
            return None
    
    def run_stability_test(self):
        """Run 5 tests with different seeds"""
        print("Starting Stability Test - 5 Generations")
        print("Testing HIGH QUALITY configuration for stability")
        
        # Load model once
        if not self.load_model():
            return
        
        # Test 5 different seeds
        seeds = [42, 123, 456, 789, 999]
        
        print(f"\n{'='*60}")
        print("RUNNING 5 STABILITY TESTS")
        print(f"{'='*60}")
        
        for i, seed in enumerate(seeds, 1):
            self.test_generation(seed, i)
            
            # Small delay between tests
            time.sleep(1)
        
        # Calculate and display results
        self.display_stability_results()
    
    def display_stability_results(self):
        """Display stability test results"""
        print(f"\n{'='*80}")
        print("STABILITY TEST RESULTS")
        print(f"{'='*80}")
        
        if not self.results:
            print("No successful tests!")
            return
        
        print(f"{'Test':<6} {'Seed':<6} {'Time':<8} {'Time/Step':<10} {'Steps/Sec':<10} {'VRAM':<8}")
        print("-" * 80)
        
        total_time = 0
        total_steps_per_sec = 0
        total_time_per_step = 0
        times = []
        
        for result in self.results:
            print(f"{result['test_num']:<6} {result['seed']:<6} {result['generation_time']:<8.1f} "
                  f"{result['time_per_step']:<10.2f} {result['steps_per_second']:<10.2f} "
                  f"{result['vram_used']:<8.1f}")
            
            total_time += result['generation_time']
            total_steps_per_sec += result['steps_per_second']
            total_time_per_step += result['time_per_step']
            times.append(result['generation_time'])
        
        # Calculate averages and stability
        avg_time = total_time / len(self.results)
        avg_steps_per_sec = total_steps_per_sec / len(self.results)
        avg_time_per_step = total_time_per_step / len(self.results)
        
        # Calculate stability (standard deviation)
        variance = sum((t - avg_time) ** 2 for t in times) / len(times)
        std_dev = variance ** 0.5
        stability_percentage = (1 - std_dev / avg_time) * 100
        
        print("-" * 80)
        print(f"{'AVERAGE':<6} {'':<6} {avg_time:<8.1f} {avg_time_per_step:<10.2f} "
              f"{avg_steps_per_sec:<10.2f} {'':<8}")
        
        print(f"\nSTABILITY ANALYSIS:")
        print(f"Average generation time: {avg_time:.1f} seconds")
        print(f"Average time per step: {avg_time_per_step:.2f} seconds")
        print(f"Average speed: {avg_steps_per_sec:.2f} steps/second")
        print(f"Time variance: {std_dev:.2f} seconds")
        print(f"Stability: {stability_percentage:.1f}%")
        print(f"Total tests: {len(self.results)}")
        
        # Stability assessment
        if stability_percentage >= 90:
            print("EXCELLENT: Very stable performance")
        elif stability_percentage >= 80:
            print("GOOD: Stable performance")
        elif stability_percentage >= 70:
            print("ACCEPTABLE: Moderately stable")
        else:
            print("NEEDS IMPROVEMENT: Unstable performance")
        
        # Quality assessment
        print(f"\nQUALITY ASSESSMENT:")
        print(f"Configuration: HIGH QUALITY")
        print(f"Steps per generation: 20")
        print(f"Expected quality: High (based on previous analysis)")
        
        return avg_time_per_step, stability_percentage

def main():
    """Main stability test function"""
    test = StabilityTest()
    test.run_stability_test()

if __name__ == "__main__":
    main()
