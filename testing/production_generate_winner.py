#!/usr/bin/env python3
"""
WINNING SDXL Generation Script - Fastest Configuration Found
Benchmark Winner: ORIGINAL_WINNING_CONFIG
Performance: 0.99s/step (59.3s estimated for 1024x1024)
Configuration: CPU Offload + VAE Slicing + Basic Scheduler
"""

import torch
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
import time
import os
import argparse
import gc
from datetime import datetime

class WinningSDXLGenerator:
    """Winning SDXL generator - fastest configuration found"""
    
    def __init__(self, model_path=None):
        self.model_path = model_path or "c:/Users/aless/Desktop/Generatore Immagini/models/checkpoints/waiIllustriousSDXL_v160.safetensors"
        self.pipe = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    def load_model(self):
        """Load SDXL model with WINNING configuration"""
        print("=== Loading WINNING SDXL Model ===")
        print(f"Model: {self.model_path}")
        print(f"Device: {self.device}")
        print("Configuration: ORIGINAL_WINNING_CONFIG (0.99s/step)")
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        # Clear cache
        torch.cuda.empty_cache()
        gc.collect()
        
        # WINNING CONFIGURATION: No low_cpu_mem_usage, basic scheduler
        print("Loading pipeline with WINNING configuration...")
        self.pipe = StableDiffusionXLPipeline.from_single_file(
            self.model_path,
            torch_dtype=torch.float16,          # Force float16
            use_safetensors=True,
            variant="fp16",
            # NO low_cpu_mem_usage parameter - this was the key!
        )
        
        # WINNING: Use basic scheduler (not from_config)
        self.pipe.scheduler = DPMSolverMultistepScheduler()
        print(f"Scheduler: {type(self.pipe.scheduler).__name__} (basic)")
        
        # WINNING OPTIMIZATIONS
        print("Applying WINNING optimizations...")
        
        # KEY: Enable CPU offload
        self.pipe.enable_model_cpu_offload()
        print("   CPU offload enabled")
        
        # WINNING: Enable VAE slicing
        self.pipe.vae.enable_slicing()
        print("   VAE slicing enabled")
        
        # NO VAE tiling
        # NO Attention slicing
        
        # Try to enable xformers
        try:
            self.pipe.enable_xformers_memory_efficient_attention()
            print("   XFormers enabled")
        except Exception:
            print("   XFormers not available")
        
        # Check memory usage
        if torch.cuda.is_available():
            vram_used = torch.cuda.memory_allocated() / 1e9
            print(f"VRAM after loading: {vram_used:.1f}GB")
        
        print("WINNING model loaded!")
        return True
    
    def generate(self, prompt, negative_prompt="", width=1024, height=1024, 
                steps=15, guidance_scale=7.5, seed=None, num_images=1):
        """Generate image with WINNING settings"""
        if not self.pipe:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        print(f"\n=== WINNING Generation ===")
        print(f"Prompt: {prompt}")
        print(f"Negative: {negative_prompt}")
        print(f"Size: {width}x{height}")
        print(f"Steps: {steps}")
        print(f"Guidance: {guidance_scale}")
        print(f"Seed: {seed if seed else 'random'}")
        
        # Set seed
        generator = torch.Generator().manual_seed(seed) if seed else None
        
        start_time = time.time()
        
        try:
            with torch.inference_mode():  # Disable gradients
                result = self.pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    num_inference_steps=steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                    num_images_per_prompt=num_images
                )
            
            generation_time = time.time() - start_time
            steps_per_second = steps / generation_time
            
            # Print performance info
            print(f"\nWINNING generation completed in {generation_time:.1f} seconds")
            print(f"Speed: {steps_per_second:.2f} steps/second")
            print(f"Time per step: {generation_time/steps:.2f} seconds")
            
            if torch.cuda.is_available():
                vram_used = torch.cuda.memory_allocated() / 1e9
                print(f"VRAM used: {vram_used:.1f}GB")
            
            return result.images, generation_time
            
        except Exception as e:
            print(f"Generation failed: {e}")
            raise
    
    def save_image(self, image, filename=None, output_dir="outputs/generated"):
        """Save image with timestamp"""
        if filename is None:
            timestamp = int(datetime.now().timestamp())
            filename = f"sdxl_winner_{timestamp}.png"
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Save image
        output_path = os.path.join(output_dir, filename)
        image.save(output_path)
        print(f"Image saved: {output_path}")
        return output_path

def main():
    """Main winning production function"""
    parser = argparse.ArgumentParser(description="WINNING SDXL Production Generator")
    parser.add_argument("--prompt", type=str, required=True, help="Generation prompt")
    parser.add_argument("--negative", type=str, default="", help="Negative prompt")
    parser.add_argument("--width", type=int, default=1024, help="Image width")
    parser.add_argument("--height", type=int, default=1024, help="Image height")
    parser.add_argument("--steps", type=int, default=15, help="Inference steps")
    parser.add_argument("--guidance", type=float, default=7.5, help="Guidance scale")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--model", type=str, help="Path to model file")
    parser.add_argument("--output", type=str, help="Output filename")
    parser.add_argument("--output-dir", type=str, default="outputs/generated", help="Output directory")
    
    args = parser.parse_args()
    
    # Initialize winning generator
    generator = WinningSDXLGenerator(args.model)
    
    try:
        # Load model
        generator.load_model()
        
        # Generate image
        images, gen_time = generator.generate(
            prompt=args.prompt,
            negative_prompt=args.negative,
            width=args.width,
            height=args.height,
            steps=args.steps,
            guidance_scale=args.guidance,
            seed=args.seed
        )
        
        # Save image
        output_path = generator.save_image(images[0], args.output, args.output_dir)
        
        # Final summary
        steps_per_second = args.steps / gen_time
        print(f"\nWINNING Generation Summary:")
        print(f"Time: {gen_time:.1f} seconds")
        print(f"Speed: {steps_per_second:.2f} steps/second")
        print(f"Time per step: {gen_time/args.steps:.2f} seconds")
        print(f"Output: {output_path}")
        print(f"Size: {args.width}x{args.height}")
        print(f"Steps: {args.steps}")
        
        # Check if we achieved the target
        if gen_time/args.steps <= 1.0:
            print("ACHIEVED: Near target performance! ")
        else:
            print(f"Best achieved: {gen_time/args.steps:.2f}s/step")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
