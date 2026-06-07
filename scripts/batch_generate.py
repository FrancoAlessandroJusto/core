#!/usr/bin/env python3
"""
Batch Generation Script - Modular Architecture Version
Uses new component-based architecture for better maintainability
"""

# === IMPORT STANDARD LIBRARIES ===
# sys: Manipolazione path Python per componenti custom
# os: Operazioni sistema operativo per gestione file
# argparse: Gestione parametri linea di comando
# time: Misurazione tempi di esecuzione e performance
# json: Serializzazione/deserializzazione dati batch
# datetime: Timestamp e logging operazioni
# pathlib: Gestione percorsi file moderna e sicura
import sys
import os
import argparse
import time
import json
from datetime import datetime
from pathlib import Path

# === AGGIUNTA PERCORSO COMPONENTI CUSTOM ===
# Path logic per import componenti modulari personalizzati
# Permette accesso a ModelLoader, ConfigManager, PipelineFactory
sys.path.append(str(Path(__file__).parent.parent / "components"))

# === IMPORT COMPONENTI MODULARI ===
# ModelLoader: Gestione caricamento modelli con caching e ottimizzazione
# ConfigManager: Gestione configurazioni, hardware detection, prompt enhancement
# GenerationConfig: Dataclass per parametri di generazione strutturati
# PipelineFactory: Creazione pipeline ottimizzate per diversi scopi
from model_loader import ModelLoader
from config_manager import ConfigManager, GenerationConfig
from pipeline_factory import PipelineFactory

class BatchSDXLGenerator:
    """
    Batch SDXL generator per generazione multipla efficiente
    Supporta generazione di più immagini con seed progression
    Usa architettura modulare per riutilizzo componenti e manutenibilità
    """
    
    def __init__(self):
        """
        Inizializzazione componenti per batch generation
        Prepara sistema per generazione multipla con tracking risultati
        """
        
        # Componenti base riutilizzati per ogni generazione del batch
        self.model_loader = ModelLoader()           # Gestione caricamento modelli
        self.config_manager = ConfigManager()        # Gestione configurazioni
        self.pipeline_factory = PipelineFactory(self.model_loader)  # Factory pipeline
        
        # Variabili di stato per batch processing
        self.pipeline = None                        # Pipeline condivisa per batch
        self.hardware_type = None                    # Hardware rilevato per ottimizzazioni
        self.batch_results = []                     # Lista risultati per tracking
    
    def setup(self):
        """
        Configurazione iniziale sistema batch
        Rileva hardware, applica ottimizzazioni, prepara ambiente
        """
        print("=== Batch SDXL Generator Setup ===")
        
        # 1. HARDWARE DETECTION: Rileva tipo GPU e capacità
        # - Determina strategie ottimizzazione da applicare
        # - Es: RTX 5060, HighVRAM, LowVRAM, etc.
        self.hardware_type = self.config_manager.detect_hardware()
        print(f"Detected hardware: {self.hardware_type}")
        
        # Print hardware info
        self.config_manager.print_hardware_info()
    
    def generate_batch(self, config: GenerationConfig):
        """Generate multiple images with batch processing"""
        print("=== BATCH GENERATION ===")
        print(f"Prompt: {config.prompt}")
        print(f"Negative: {config.negative_prompt}")
        print(f"Size: {config.width}x{config.height}")
        print(f"Steps: {config.steps}")
        print(f"Guidance: {config.guidance_scale}")
        print(f"Batch Size: {config.batch_size}")
        print(f"Base Seed: {config.base_seed}")
        print(f"Output Dir: {config.output_dir}")
        
        # Validate configuration
        if not self.config_manager.validate_config(config):
            raise ValueError("Invalid configuration")
        
        # Create pipeline (reuse for all images)
        print("Creating optimized pipeline...")
        self.pipeline = self.pipeline_factory.create_txt2img_pipeline(
            config, 
            self.hardware_type
        )
        
        # Generate batch
        print(f"\nGenerating {config.batch_size} images...")
        print("-" * 60)
        
        batch_start_time = time.time()
        
        for i in range(config.batch_size):
            # Calculate seed for this image
            seed = None
            if config.base_seed is not None:
                seed = config.base_seed + i
            
            print(f"\n--- Image {i+1}/{config.batch_size} (Seed: {seed}) ---")
            
            # Generate single image
            result = self._generate_single_image(config, seed, i+1)
            self.batch_results.append(result)
        
        batch_time = time.time() - batch_start_time
        
        # Save batch summary
        summary_path = self._save_batch_summary(batch_time, config)
        
        # Print batch results
        self._print_batch_results(batch_time, config, summary_path)
        
        return summary_path
    
    def _generate_single_image(self, config: GenerationConfig, seed: int, image_num: int) -> dict:
        """Generate single image in batch"""
        import torch
        
        # Set seed
        if seed is not None:
            torch.manual_seed(seed)
        
        # Generate image
        start_time = time.time()
        
        with torch.inference_mode():
            result = self.pipeline(
                prompt=config.prompt,
                negative_prompt=config.negative_prompt,
                num_inference_steps=config.steps,
                guidance_scale=config.guidance_scale,
                width=config.width,
                height=config.height,
                num_images_per_prompt=1
            )
        
        generation_time = time.time() - start_time
        
        # Save image
        image = result.images[0]
        output_path = self._save_image(image, config, seed, image_num)
        
        # Create result record
        result_data = {
            'image_number': image_num,
            'seed': seed,
            'generation_time': generation_time,
            'steps_per_second': config.steps / generation_time,
            'output_path': output_path,
            'config': {
                'prompt': config.prompt,
                'negative_prompt': config.negative_prompt,
                'steps': config.steps,
                'guidance_scale': config.guidance_scale,
                'width': config.width,
                'height': config.height
            }
        }
        
        # Print single image results
        print(f"Time: {generation_time:.1f}s")
        print(f"Speed: {result_data['steps_per_second']:.2f} steps/second")
        print(f"Time per step: {generation_time/config.steps:.2f}s")
        
        try:
            vram_used = torch.cuda.memory_allocated() / 1e9
            print(f"VRAM: {vram_used:.1f}GB")
        except:
            print("VRAM: Unable to determine")
        
        print(f"Saved: {output_path}")
        
        return result_data
    
    def _save_image(self, image, config: GenerationConfig, seed: int, image_num: int) -> str:
        """Save generated image"""
        # Create output directory
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate filename
        timestamp = int(time.time())
        filename = f"batch_{image_num:02d}_seed_{seed}_{timestamp}.png"
        
        output_path = output_dir / filename
        
        # Save image
        image.save(output_path)
        
        return str(output_path)
    
    def _save_batch_summary(self, batch_time: float, config: GenerationConfig) -> str:
        """Save batch summary to JSON"""
        # Create summary data
        summary = {
            'batch_info': {
                'timestamp': datetime.now().isoformat(),
                'prompt': config.prompt,
                'negative_prompt': config.negative_prompt,
                'batch_size': config.batch_size,
                'base_seed': config.base_seed,
                'steps': config.steps,
                'guidance_scale': config.guidance_scale,
                'width': config.width,
                'height': config.height,
                'hardware_type': self.hardware_type
            },
            'performance': {
                'total_batch_time': batch_time,
                'average_generation_time': batch_time / config.batch_size,
                'images_generated': len(self.batch_results),
                'average_steps_per_second': sum(r['steps_per_second'] for r in self.batch_results) / len(self.batch_results)
            },
            'results': self.batch_results
        }
        
        # Save summary
        output_dir = Path(config.output_dir)
        timestamp = int(time.time())
        summary_path = output_dir / f"batch_summary_{timestamp}.json"
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        return str(summary_path)
    
    def _print_batch_results(self, batch_time: float, config: GenerationConfig, summary_path: str):
        """Print batch generation results"""
        print("\n" + "=" * 60)
        print("BATCH GENERATION COMPLETE")
        print("=" * 60)
        print(f"Total batch time: {batch_time:.1f} seconds")
        print(f"Average generation time: {batch_time/config.batch_size:.1f} seconds")
        print(f"Images generated: {len(self.batch_results)}/{config.batch_size}")
        print(f"Output directory: {config.output_dir}")
        print(f"Batch summary saved: {summary_path}")
        
        print(f"\nBatch generation completed successfully!")
        print(f"Generated {len(self.batch_results)} images in {config.output_dir}")
    
    def cleanup(self):
        """Cleanup resources"""
        if self.pipeline:
            del self.pipeline
            self.model_loader.clear_cache()
        
        import torch
        import gc
        torch.cuda.empty_cache()
        gc.collect()

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Batch SDXL Generation - Modular Version")
    parser.add_argument("--prompt", required=True, help="Text prompt for generation")
    parser.add_argument("--negative", default="", help="Negative prompt")
    parser.add_argument("--batch-size", type=int, default=4, help="Number of images to generate")
    parser.add_argument("--base-seed", type=int, help="Base seed for batch")
    parser.add_argument("--steps", type=int, default=20, help="Number of inference steps")
    parser.add_argument("--guidance", type=float, default=7.5, help="Guidance scale")
    parser.add_argument("--width", type=int, default=1024, help="Image width")
    parser.add_argument("--height", type=int, default=1024, help="Image height")
    parser.add_argument("--model", help="Model file path")
    parser.add_argument("--output-dir", default="outputs/generated", help="Output directory")
    parser.add_argument("--scheduler", default="dpmpp_2m", help="Scheduler name")
    
    args = parser.parse_args()
    
    # Create generator
    generator = BatchSDXLGenerator()
    
    try:
        # Setup
        generator.setup()
        
        # Create configuration
        config = generator.config_manager.get_generation_config(
            prompt=args.prompt,
            negative_prompt=args.negative,
            batch_size=args.batch_size,
            base_seed=args.base_seed,
            steps=args.steps,
            guidance_scale=args.guidance,
            width=args.width,
            height=args.height,
            model_path=args.model or None,
            output_dir=args.output_dir,
            scheduler_name=args.scheduler
        )
        
        # Generate batch
        summary_path = generator.generate_batch(config)
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    finally:
        # Cleanup
        generator.cleanup()

if __name__ == "__main__":
    exit(main())
