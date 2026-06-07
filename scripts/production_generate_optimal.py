#!/usr/bin/env python3
"""
Optimal SDXL Generation Script - Modular Architecture Version
Uses new component-based architecture for better maintainability
"""

# === IMPORT STANDARD PYTHON LIBRARIES ===
# sys: Per manipolare il path di Python e caricare moduli custom
# os: Per operazioni sul sistema operativo (file, directory)
# argparse: Per gestire parametri da linea di comando
# time: Per misurare tempi di esecuzione
# datetime: Per timestamp e logging
# pathlib: Per gestire percorsi di file in modo moderno e sicuro
import sys
import os
import argparse
import time
from datetime import datetime
from pathlib import Path

# === AGGIUNTA PERCORSO COMPONENTI CUSTOM ===
# Spiegazione dettagliata:
# 1. __file__ = percorso completo di questo file (production_generate_optimal.py)
# 2. Path(__file__).parent = directory di questo file (core/scripts/)
# 3. Path(__file__).parent.parent = directory parent (core/)
# 4. / "components" = aggiunge "components" al percorso (core/components/)
# 5. sys.path.append() = dice a Python di cercare moduli anche in questa directory
# In questo modo possiamo importare i nostri componenti modulari
sys.path.append(str(Path(__file__).parent.parent / "components"))

# === IMPORT COMPONENTI MODULARI CUSTOM ===
# ModelLoader: Classe che gestisce il caricamento dei modelli AI (es. Stable Diffusion)
# ConfigManager: Classe che gestisce tutte le configurazioni (parametri, hardware, ottimizzazioni)
# GenerationConfig: Dataclass che contiene tutti i parametri per la generazione di immagini
# PipelineFactory: Classe che crea e ottimizza le pipeline di AI per diversi scopi
from model_loader import ModelLoader
from config_manager import ConfigManager, GenerationConfig
from pipeline_factory import PipelineFactory

class OptimalSDXLGenerator:
    """Optimal SDXL generator using modular components"""
    
    def __init__(self):
        """
        Costruttore della classe: inizializza tutti i componenti necessari
        Spiegazione per neofiti:
        - __init__ viene chiamato automaticamente quando creiamo: generator = OptimalSDXLGenerator()
        - self. indica le variabili che appartengono a questa istanza specifica
        - Ogni componente ha un compito preciso (principio di Single Responsibility)
        """
        
        # 1. MODELLOADER: Gestisce il caricamento dei modelli AI
        # - Carica il modello Stable Diffusion dalla memoria
        # - Gestisce la VRAM e il device (GPU/CPU)
        # - Fa caching per non ricaricare ogni volta
        self.model_loader = ModelLoader()
        
        # 2. CONFIGMANAGER: Gestisce tutte le configurazioni
        # - Rileva l'hardware (RTX 5060, etc.)
        # - Applica ottimizzazioni specifiche per l'hardware
        # - Gestisce i parametri di generazione (prompt, steps, etc.)
        self.config_manager = ConfigManager()
        
        # 3. PIPELINEFACTORY: Crea le pipeline di generazione
        # - Riceve ModelLoader come dipendenza (Dependency Injection)
        # - Crea pipeline ottimizzate per txt2img, img2img, inpainting
        # - Applica le ottimizzazioni hardware alla pipeline
        self.pipeline_factory = PipelineFactory(self.model_loader)
        
        # 4. PIPELINE: Placeholder per la pipeline di generazione
        # - Inizializzato a None perché la creiamo solo quando necessario
        # - Lazy initialization: risparmia VRAM fino al momento della generazione
        self.pipeline = None
        
        # 5. HARDWARE_TYPE: Placeholder per il tipo di hardware rilevato
        # - Inizializzato a None perché viene rilevato nel metodo setup()
        # - Es: "rtx5060", "highvram", "lowvram", etc.
        self.hardware_type = None
    
    def setup(self):
        """
        Metodo di setup: prepara il sistema per la generazione
        - setup() viene chiamato dopo __init__ per preparare l'hardware
        - Rileva la GPU e applica le ottimizzazioni specifiche
        - Stampa informazioni utili per debugging
        """
        print("=== Optimal SDXL Generator Setup ===")
        
        # 1. HARDWARE DETECTION: Rileva il tipo di hardware disponibile
        # - ConfigManager.detect_hardware() controlla la GPU (RTX 5060, etc.)
        # - Restituisce una stringa come "rtx5060", "highvram", "lowvram"
        # - Questo determina quali ottimizzazioni applicare
        self.hardware_type = self.config_manager.detect_hardware()
        print(f"Detected hardware: {self.hardware_type}")
        
        # 2. PRINT HARDWARE INFO: Mostra dettagli tecnici
        # - VRAM disponibile, versione CUDA, driver, etc.
        # - Utile per debugging e verifica configurazione
        self.config_manager.print_hardware_info()
    
    def generate(self, config: GenerationConfig):
        """
        Metodo principale: genera l'immagine con la configurazione data
        - config: oggetto con tutti i parametri (prompt, steps, etc.)
        - Questo metodo esegue l'intero processo di generazione
        - Ritorna l'immagine generata come oggetto PIL
        """
        print("=== Optimal Generation ===")
        
        # 1. PRINT CONFIGURATION: Mostra i parametri di generazione
        # - Utile per verificare che tutto sia corretto prima di iniziare
        # - Include prompt enhancement e weighting se abilitati
        print(f"Prompt: {config.prompt}")
        print(f"Negative: {config.negative_prompt}")
        print(f"Size: {config.width}x{config.height}")
        print(f"Steps: {config.steps}")
        print(f"Guidance: {config.guidance_scale}")
        print(f"Seed: {config.seed}")
        
        # 2. VALIDATE CONFIGURATION: Controlla che i parametri siano validi
        # - Verifica che il modello esista, le dimensioni siano multiple di 64, etc.
        # - Se qualcosa è sbagliato, lancia un errore prima di caricare il modello
        if not self.config_manager.validate_config(config):
            raise ValueError("Invalid configuration")
        
        # 3. CREATE PIPELINE: Crea la pipeline di generazione ottimizzata
        # - PipelineFactory.create_txt2img_pipeline() crea la pipeline SDXL
        # - Applica le ottimizzazioni specifiche per l'hardware rilevato
        # - La pipeline è l'oggetto che effettivamente genera l'immagine
        print("Creating optimized pipeline...")
        self.pipeline = self.pipeline_factory.create_txt2img_pipeline(
            config,      # Parametri di generazione
            self.hardware_type  # Tipo di hardware per ottimizzazioni
        )
        
        # Set seed for reproducibility
        if config.seed is not None:
            import torch
            torch.manual_seed(config.seed)
        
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
        output_path = self._save_image(image, config)
        
        # Print results
        self._print_results(generation_time, config, output_path)
        
        return output_path
    
    def _save_image(self, image, config: GenerationConfig) -> str:
        """Save generated image"""
        # Create output directory
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate filename
        timestamp = int(time.time())
        if config.output_name:
            filename = f"{config.output_name}_{timestamp}.png"
        else:
            filename = f"sdxl_optimal_{timestamp}.png"
        
        output_path = output_dir / filename
        
        # Save image
        image.save(output_path)
        
        return str(output_path)
    
    def _print_results(self, generation_time: float, config: GenerationConfig, output_path: str):
        """Print generation results"""
        print(f"\nOptimal generation completed in {generation_time:.1f} seconds")
        print(f"Speed: {config.steps/generation_time:.2f} steps/second")
        print(f"Time per step: {generation_time/config.steps:.2f} seconds")
        
        # VRAM usage
        try:
            import torch
            vram_used = torch.cuda.memory_allocated() / 1e9
            print(f"VRAM used: {vram_used:.1f}GB")
        except:
            print("VRAM: Unable to determine")
        
        print(f"Image saved: {output_path}")
        
        print("\nOptimal Generation Summary:")
        print(f"Time: {generation_time:.1f} seconds")
        print(f"Speed: {config.steps/generation_time:.2f} steps/second")
        print(f"Time per step: {generation_time/config.steps:.2f} seconds")
        print(f"Output: {output_path}")
        print(f"Size: {config.width}x{config.height}")
        print(f"Steps: {config.steps}")
    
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
    parser = argparse.ArgumentParser(description="Optimal SDXL Generation - Modular Version")
    parser.add_argument("--prompt", required=True, help="Text prompt for generation")
    parser.add_argument("--negative", default="", help="Negative prompt")
    parser.add_argument("--steps", type=int, default=20, help="Number of inference steps")
    parser.add_argument("--guidance", type=float, default=7.5, help="Guidance scale")
    parser.add_argument("--width", type=int, default=1024, help="Image width")
    parser.add_argument("--height", type=int, default=1024, help="Image height")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--model", help="Model file path")
    parser.add_argument("--output", help="Output filename")
    parser.add_argument("--output-dir", default="outputs/generated", help="Output directory")
    parser.add_argument("--scheduler", default="dpmpp_2m", help="Scheduler name")
    
    args = parser.parse_args()
    
    # Create generator
    generator = OptimalSDXLGenerator()
    
    try:
        # Setup
        generator.setup()
        
        # Create configuration
        config_kwargs = {
            'prompt': args.prompt,
            'negative_prompt': args.negative,
            'steps': args.steps,
            'guidance_scale': args.guidance,
            'width': args.width,
            'height': args.height,
            'seed': args.seed,
            'output_name': args.output,
            'output_dir': args.output_dir,
            'scheduler_name': args.scheduler
        }
        
        # Only add model_path if provided
        if args.model:
            config_kwargs['model_path'] = args.model
        
        config = generator.config_manager.get_generation_config(**config_kwargs)
        
        # Generate image
        output_path = generator.generate(config)
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    finally:
        # Cleanup
        generator.cleanup()

if __name__ == "__main__":
    exit(main())
