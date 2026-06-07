#!/usr/bin/env python3
"""
Ultra-Optimized SDXL Generation Script - Maximum Performance for RTX 5060 8GB
Target: ~0.7s/step (10.5 seconds total for 1024x1024)
Configuration: CPU Offload + VAE Slicing + DPMSolver + Additional Optimizations
"""

import torch
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
import time
import os
import argparse
import gc
from datetime import datetime

class UltraOptimizedSDXLGenerator:
    """Ultra-optimized SDXL generator for RTX 5060"""
    
    def __init__(self, model_path=None):
        self.model_path = model_path or "c:/Users/aless/Desktop/Generatore Immagini/models/checkpoints/waiIllustriousSDXL_v160.safetensors"
        self.pipe = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    def load_model(self):
        """Load SDXL model with ultra-optimal settings"""
        print("=== Loading Ultra-Optimized SDXL Model ===")
        print(f"Model: {self.model_path}")
        print(f"Device: {self.device}")
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        # Clear cache completely
        torch.cuda.empty_cache()
        gc.collect()
        
        # Set optimizations BEFORE loading
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        
        # Load with maximum optimizations
        print("Loading pipeline with ultra optimizations...")
        self.pipe = StableDiffusionXLPipeline.from_single_file(
            self.model_path,
            torch_dtype=torch.float16,          # Force float16
            use_safetensors=True,
            variant="fp16",
            low_cpu_mem_usage=True,            # Reduce CPU memory
            use_fast_tokenizer=True,            # Faster tokenization
            add_watermarker=False,              # Disable watermark
            extract_ema=False,                  # Don't extract EMA weights
        )
        
        # Use fastest scheduler configuration
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config,
            algorithm_type="dpmsolver++",       # Faster variant
            solver_order=2,                     # Lower order for speed
            use_karras_sigmas=False             # Disable Karras for speed
        )
        print(f"Scheduler: {type(self.pipe.scheduler).__name__} (dpmsolver++)")
        
        # ULTRA OPTIMIZATION FOR RTX 5060 8GB
        print("Applying ultra RTX 5060 optimizations...")
        
        # KEY: Enable CPU offload (best performance found)
        self.pipe.enable_model_cpu_offload()
        print("   Model CPU offload enabled")
        
        # Enable VAE slicing (minimal impact, good for memory)
        self.pipe.vae.enable_slicing()
        print("   VAE slicing enabled")
        
        # Enable VAE tiling for better memory management
        self.pipe.vae.enable_tiling()
        print("   VAE tiling enabled")
        
        # Enable sequential CPU offload for better performance
        self.pipe.enable_sequential_cpu_offload()
        print("   Sequential CPU offload enabled")
        
        # Try to enable xformers
        try:
            self.pipe.enable_xformers_memory_efficient_attention()
            print("   XFormers enabled")
        except Exception:
            print("   XFormers not available, using standard attention")
        
        # Additional optimizations
        if hasattr(self.pipe, 'enable_vae_slicing'):
            self.pipe.enable_vae_slicing()
            print("   Additional VAE slicing enabled")
            
        # Disable safety checker for speed
        if hasattr(self.pipe, 'safety_checker'):
            self.pipe.safety_checker = None
            print("   Safety checker disabled for speed")
        
        # Check memory usage
        if torch.cuda.is_available():
            vram_used = torch.cuda.memory_allocated() / 1e9
            print(f"VRAM after loading: {vram_used:.1f}GB")
        
        print("Ultra-optimized model loaded!")
        return True
    
    def generate(self, prompt, negative_prompt="", width=1024, height=1024, 
                steps=15, guidance_scale=7.5, seed=None, num_images=1):
        """Generate image with ultra-optimal settings"""
        if not self.pipe:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        print(f"\n=== Ultra-Optimized Generation ===")
        print(f"Prompt: {prompt}")
        print(f"Negative: {negative_prompt}")
        print(f"Size: {width}x{height}")
        print(f"Steps: {steps}")
        print(f"Guidance: {guidance_scale}")
        print(f"Seed: {seed if seed else 'random'}")
        
        # Set seed
        generator = torch.Generator().manual_seed(seed) if seed else None
        
        # Clear cache before generation
        torch.cuda.empty_cache()
        
        start_time = time.time()
        
        try:
            # Ultra-optimized generation settings
            with torch.inference_mode():  # Disable gradients
                with torch.autocast("cuda", dtype=torch.float16):  # Use autocast
                    result = self.pipe(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        width=width,
                        height=height,
                        num_inference_steps=steps,
                        guidance_scale=guidance_scale,
                        generator=generator,
                        num_images_per_prompt=num_images,
                        # Additional optimizations
                        latents=None,  # Generate fresh latents
                        return_dict=True,
                    )
            
            generation_time = time.time() - start_time
            steps_per_second = steps / generation_time
            
            # Print performance info
            print(f"\nUltra generation completed in {generation_time:.1f} seconds")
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
            filename = f"sdxl_ultra_{timestamp}.png"
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Save image
        output_path = os.path.join(output_dir, filename)
        image.save(output_path)
        print(f"Image saved: {output_path}")
        return output_path

def main():
    """Main ultra-optimized production function"""
    parser = argparse.ArgumentParser(description="Ultra-Optimized SDXL Production Generator")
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
    
    # Initialize ultra generator
    generator = UltraOptimizedSDXLGenerator(args.model)
    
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
        print(f"\nUltra Generation Summary:")
        print(f"Time: {gen_time:.1f} seconds")
        print(f"Speed: {steps_per_second:.2f} steps/second")
        print(f"Time per step: {gen_time/args.steps:.2f} seconds")
        print(f"Output: {output_path}")
        print(f"Size: {args.width}x{args.height}")
        print(f"Steps: {args.steps}")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
