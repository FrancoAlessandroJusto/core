#!/usr/bin/env python3
"""
Enhanced AI Image Generator with img2img, ControlNet, and Inpainting
Uses modular components for better maintainability
"""

# === IMPORT STANDARD LIBRARIES ===
# sys: Manipolazione path Python per caricare componenti custom
# os: Operazioni sistema operativo per gestione file e directory
# argparse: Gestione parametri da linea di comando
# torch: Framework principale per deep learning e GPU operations
# PIL: Python Imaging Library per manipolazione immagini
# pathlib: Gestione percorsi file in modo moderno e sicuro
import sys
import os
import argparse
import torch
from PIL import Image
from pathlib import Path

# === AGGIUNTA PERCORSO COMPONENTI CUSTOM ===
# Path logic: __file__ → parent → parent → components
# Permette import dei componenti modulari personalizzati
sys.path.append(str(Path(__file__).parent.parent / "components"))

# === IMPORT COMPONENTI MODULARI ===
# ModelLoader: Gestione caricamento modelli AI con caching
# ConfigManager: Gestione configurazioni e hardware detection
# GenerationConfig: Dataclass per parametri generazione immagini
# PipelineFactory: Creazione pipeline ottimizzate per diversi scopi
from model_loader import ModelLoader
from config_manager import ConfigManager, GenerationConfig
from pipeline_factory import PipelineFactory

# === IMPORT DIFFUSERS PIPELINES ===
# StableDiffusionPipeline: Pipeline base per Stable Diffusion
# StableDiffusionXLPipeline: Pipeline ottimizzata per SDXL (1024x1024)
# AutoPipelineForImage2Image: Pipeline automatica per img2img
# StableDiffusionInpaintPipeline: Pipeline specializzata per inpainting
# ControlNetModel: Modelli ControlNet per controllo preciso generazione
from diffusers import (
    StableDiffusionPipeline, 
    StableDiffusionXLPipeline,
    AutoPipelineForImage2Image,
    StableDiffusionInpaintPipeline,
    ControlNetModel,
)

# === IMPORT UTILITIES ===
# load_image: Funzione diffusers per caricare immagini da URL/path
# load_file: Funzione safetensors per caricare modelli .safetensors
# cv2: OpenCV per computer vision e image processing
# numpy: Numerical computing per array operations
# ImageDraw: PIL per disegno e manipolazione grafica
from diffusers.utils import load_image
from safetensors.torch import load_file
import cv2
import numpy as np
from PIL import Image, ImageDraw

# === IMPORT SCHEDULERS ===
# Scheduler diversi determinano metodi di sampling e qualità generazione
# DDIMScheduler: Denoising Diffusion Implicit Models - veloce e stabile
# EulerDiscreteScheduler: Metodo Euler per sampling discreto
# EulerAncestralDiscreteScheduler: Variante ancestry per migliore qualità
# DPMSolverMultistepScheduler: Metodo multistep per alta qualità
# DPMSolverSinglestepScheduler: Variante single-step per velocità
# HeunDiscreteScheduler: Metodo Heun per precisione elevata
from diffusers import (
    DDIMScheduler,
    EulerDiscreteScheduler,
    EulerAncestralDiscreteScheduler,
    DPMSolverMultistepScheduler,
    DPMSolverSinglestepScheduler,
    HeunDiscreteScheduler,
    LMSDiscreteScheduler,
    KDPM2DiscreteScheduler,
    KDPM2AncestralDiscreteScheduler,
    UniPCMultistepScheduler
)

# === SCHEDULER MAPPING ===
# Mappa nomi user-friendly alle classi scheduler effettive
# Permette agli utenti di specificare scheduler con nomi semplici da CLI
# Es: --scheduler ddim invece di dover importare DDIMScheduler
SCHEDULER_MAP = {
    'ddim': DDIMScheduler,                    # Denoising Diffusion Implicit Models
    'euler': EulerDiscreteScheduler,          # Metodo Euler discreto
    'euler_a': EulerAncestralDiscreteScheduler, # Euler Ancestral per qualità
    'dpmpp_2m': DPMSolverMultistepScheduler,  # DPM++ 2M - alta qualità
    'dpmpp_sde': DPMSolverSinglestepScheduler, # DPM++ SDE - velocità
    'heun': HeunDiscreteScheduler,            # Metodo Heun - precisione
    'lms': LMSDiscreteScheduler,              # Linear Multistep Method
    'kdpm2': KDPM2DiscreteScheduler,          # Karras DPM2 - stabilità
    'kdpm2_a': KDPM2AncestralDiscreteScheduler, # Karras DPM2 Ancestral
    'unipc': UniPCMultistepScheduler          # Unified Predictor-Corrector
}

class EnhancedSDXLGenerator:
    """
    Enhanced SDXL generator con supporto multi-modale
    Supporta txt2img, img2img, inpainting, e ControlNet
    Usa architettura modulare per manutenibilità e flessibilità
    """
    
    def __init__(self):
        """
        Inizializzazione componenti per generazione multi-modale
        Ogni pipeline viene creata on-demand per ottimizzare VRAM
        """
        
        # Componenti base condivisi tra tutte le pipeline
        self.model_loader = ModelLoader()           # Gestione caricamento modelli
        self.config_manager = ConfigManager()        # Gestione configurazioni
        self.pipeline_factory = PipelineFactory(self.model_loader)  # Factory pipeline
        
        # Variabili di stato
        self.hardware_type = None                    # Tipo hardware rilevato
        
        # Pipeline separate per ogni modalità (lazy initialization)
        self.txt2img_pipeline = None                 # Pipeline per testo→immagine
        self.img2img_pipeline = None                 # Pipeline per immagine→immagine
        self.inpainting_pipeline = None              # Pipeline per inpainting
        
    def initialize(self):
        """
        Inizializzazione sistema con hardware detection
        Rileva GPU, applica ottimizzazioni, prepara sistema
        """
        print("=== Enhanced SDXL Generator Setup ===")
        self.hardware_type = self.config_manager.detect_hardware()
        self.config_manager.print_hardware_info()
        
    def load_txt2img_pipeline(self, config: GenerationConfig):
        """Load text-to-image pipeline"""
        self.txt2img_pipeline = self.pipeline_factory.create_txt2img_pipeline(
            config, 
            self.hardware_type
        )
        return self.txt2img_pipeline
        
    def load_img2img_pipeline(self, config: GenerationConfig):
        """Load image-to-image pipeline"""
        self.img2img_pipeline = self.pipeline_factory.create_img2img_pipeline(
            config,
            self.hardware_type
        )
        return self.img2img_pipeline
        
    def load_inpainting_pipeline(self, config: GenerationConfig):
        """Load inpainting pipeline"""
        self.inpainting_pipeline = self.pipeline_factory.create_inpainting_pipeline(
            config,
            self.hardware_type
        )
        return self.inpainting_pipeline
        
    def generate_txt2img(self, config: GenerationConfig):
        """Generate image from text"""
        if not self.txt2img_pipeline:
            self.load_txt2img_pipeline(config)
            
        print(f"=== Text-to-Image Generation ===")
        print(f"Prompt: {config.prompt}")
        print(f"Negative: {config.negative_prompt}")
        print(f"Steps: {config.steps}")
        print(f"Guidance: {config.guidance_scale}")
        print(f"Size: {config.width}x{config.height}")
        
        # Set seed
        if config.seed is not None:
            torch.manual_seed(config.seed)
        
        # Generate
        with torch.inference_mode():
            result = self.txt2img_pipeline(
                prompt=config.prompt,
                negative_prompt=config.negative_prompt,
                num_inference_steps=config.steps,
                guidance_scale=config.guidance_scale,
                width=config.width,
                height=config.height,
                num_images_per_prompt=1
            )
        
        return result.images[0]
        
    def generate_img2img(self, image_path: str, config: GenerationConfig, strength: float = 0.8):
        """Generate image from image"""
        if not self.img2img_pipeline:
            self.load_img2img_pipeline(config)
            
        print(f"=== Image-to-Image Generation ===")
        print(f"Input: {image_path}")
        print(f"Prompt: {config.prompt}")
        print(f"Strength: {strength}")
        print(f"Steps: {config.steps}")
        
        # Load input image
        input_image = Image.open(image_path)
        
        # Set seed
        if config.seed is not None:
            torch.manual_seed(config.seed)
        
        # Generate
        with torch.inference_mode():
            result = self.img2img_pipeline(
                prompt=config.prompt,
                negative_prompt=config.negative_prompt,
                image=input_image,
                strength=strength,
                num_inference_steps=config.steps,
                guidance_scale=config.guidance_scale,
                num_images_per_prompt=1
            )
        
        return result.images[0]
        
    def generate_inpainting(self, image_path: str, mask_path: str, config: GenerationConfig):
        """Generate inpainting"""
        if not self.inpainting_pipeline:
            self.load_inpainting_pipeline(config)
            
        print(f"=== Inpainting Generation ===")
        print(f"Input: {image_path}")
        print(f"Mask: {mask_path}")
        print(f"Prompt: {config.prompt}")
        print(f"Steps: {config.steps}")
        
        # Load images
        input_image = Image.open(image_path)
        mask_image = Image.open(mask_path)
        
        # Set seed
        if config.seed is not None:
            torch.manual_seed(config.seed)
        
        # Generate
        with torch.inference_mode():
            result = self.inpainting_pipeline(
                prompt=config.prompt,
                negative_prompt=config.negative_prompt,
                image=input_image,
                mask_image=mask_image,
                num_inference_steps=config.steps,
                guidance_scale=config.guidance_scale,
                num_images_per_prompt=1
            )
        
        return result.images[0]
        
    def save_image(self, image, config: GenerationConfig, mode: str = "generated"):
        """Save generated image"""
        # Create output directory
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate filename
        timestamp = int(time.time())
        filename = f"{mode}_{timestamp}.png"
        output_path = output_dir / filename
        
        # Save image
        image.save(output_path)
        print(f"Image saved: {output_path}")
        
        return str(output_path)
        
    def cleanup(self):
        """Cleanup resources"""
        for pipeline in [self.txt2img_pipeline, self.img2img_pipeline, self.inpainting_pipeline]:
            if pipeline:
                del pipeline
        
        self.model_loader.clear_cache()

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Enhanced SDXL Generation - Modular Version")
    parser.add_argument("--mode", choices=['txt2img', 'img2img', 'inpainting'], required=True, help="Generation mode")
    parser.add_argument("--prompt", required=True, help="Text prompt")
    parser.add_argument("--negative", default="", help="Negative prompt")
    parser.add_argument("--image", help="Input image path (for img2img/inpainting)")
    parser.add_argument("--mask", help="Mask image path (for inpainting)")
    parser.add_argument("--strength", type=float, default=0.8, help="Image-to-image strength")
    parser.add_argument("--steps", type=int, default=20, help="Number of steps")
    parser.add_argument("--guidance", type=float, default=7.5, help="Guidance scale")
    parser.add_argument("--width", type=int, default=1024, help="Image width")
    parser.add_argument("--height", type=int, default=1024, help="Image height")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--model", help="Model file path")
    parser.add_argument("--output-dir", default="outputs/generated", help="Output directory")
    parser.add_argument("--scheduler", default="dpmpp_2m", help="Scheduler name")
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.mode in ['img2img', 'inpainting'] and not args.image:
        parser.error(f"--image required for {args.mode} mode")
    
    if args.mode == 'inpainting' and not args.mask:
        parser.error("--mask required for inpainting mode")
    
    # Create generator
    generator = EnhancedSDXLGenerator()
    
    try:
        # Initialize
        generator.initialize()
        
        # Create configuration
        config_kwargs = {
            'prompt': args.prompt,
            'negative_prompt': args.negative,
            'steps': args.steps,
            'guidance_scale': args.guidance,
            'width': args.width,
            'height': args.height,
            'seed': args.seed,
            'output_dir': args.output_dir,
            'scheduler_name': args.scheduler
        }
        
        if args.model:
            config_kwargs['model_path'] = args.model
        
        config = generator.config_manager.get_generation_config(**config_kwargs)
        
        # Generate based on mode
        if args.mode == 'txt2img':
            image = generator.generate_txt2img(config)
        elif args.mode == 'img2img':
            image = generator.generate_img2img(args.image, config, args.strength)
        elif args.mode == 'inpainting':
            image = generator.generate_inpainting(args.image, args.mask, config)
        
        # Save image
        output_path = generator.save_image(image, config, args.mode)
        
        print(f"\nGeneration completed successfully!")
        print(f"Output: {output_path}")
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    finally:
        generator.cleanup()

if __name__ == "__main__":
    import time
    exit(main())
