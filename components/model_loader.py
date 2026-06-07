#!/usr/bin/env python3
"""
Model Loader Component
Handles all model loading logic for Stable Diffusion pipelines
"""

# === IMPORT LIBRARIES ===
# torch: Framework principale per deep learning e GPU operations
# os: Operazioni sistema operativo per gestione file modelli
# pathlib: Gestione percorsi file in modo moderno e sicuro
# typing: Type hints per type safety e documentazione
# diffusers: Hugging Face library per diffusion models
# gc: Garbage collection per memory management
import torch
import os
from pathlib import Path
from typing import Optional, Union
from diffusers import (
    StableDiffusionXLPipeline,          # Pipeline SDXL per alta risoluzione
    StableDiffusionPipeline,            # Pipeline SD 1.5 per compatibilità legacy
    AutoPipelineForText2Image,         # Pipeline automatica txt2img (compatibile multi-format)
    AutoPipelineForImage2Image,        # Pipeline automatica img2img
    AutoPipelineForInpainting,         # Pipeline automatica inpainting
    StableDiffusionInpaintPipeline     # Pipeline specializzata inpainting
)
import gc

class ModelLoader:
    """
    Centralized model loading con caching e ottimizzazione
    Gestisce caricamento, caching, e memory management per tutti i modelli
    Supporta diversi formati (.safetensors, .ckpt) e ottimizzazioni hardware
    """
    
    def __init__(self):
        """
        Inizializzazione ModelLoader con tracking stati
        Prepara sistema per caching modelli e device management
        """
        
        # Cache per modelli già caricati (evita ricaricamenti)
        # Key: model_path, Value: pipeline object
        self._loaded_models = {}
        
        # Device corrente per coerenza tra caricamenti
        # Es: "cuda", "cpu" - determinato da detect_device()
        self._current_device = None
        
    def detect_device(self) -> str:
        """
        Rileva device ottimale per caricamento modelli
        Priorità: CUDA GPU > CPU (fallback)
        Memorizza device per uso consistente
        """
        if torch.cuda.is_available():
            device = "cuda"
            self._current_device = device
            print(f"GPU detected: {torch.cuda.get_device_name(0)}")
            print(f"CUDA version: {torch.version.cuda}")
        else:
            device = "cpu"
            self._current_device = device
            print("CUDA not available, using CPU")
        return device
    
    def load_sdxl_model(
        self, 
        model_path: Union[str, Path],
        torch_dtype: torch.dtype = torch.float16,
        use_safetensors: bool = True,
        variant: str = "fp16",
        low_cpu_mem_usage: bool = True
    ) -> AutoPipelineForText2Image:
        """
        Load model with automatic pipeline detection and fallback
        Tries SDXL pipeline first, falls back to AutoPipeline for compatibility
        
        Args:
            model_path: Path to model file
            torch_dtype: Data type for model
            use_safetensors: Use safetensors format
            variant: Model variant
            low_cpu_mem_usage: Use low CPU memory mode
        
        Returns:
            Loaded pipeline (SDXL or AutoPipeline)
        """
        model_path = Path(model_path)
        
        # Check cache first
        cache_key = str(model_path)
        if cache_key in self._loaded_models:
            print(f"Using cached model: {model_path.name}")
            return self._loaded_models[cache_key]
        
        # Validate model file
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        if not model_path.suffix.lower() in ['.safetensors', '.ckpt']:
            raise ValueError(f"Unsupported model format: {model_path.suffix}")
        
        print(f"Loading model: {model_path.name}")
        print(f"Device: {self.detect_device()}")
        
        # Clear cache before loading
        self.clear_cache()
        
        try:
            # Prima prova con SDXL pipeline (per modelli SDXL completi)
            print("Trying SDXL pipeline...")
            pipeline = StableDiffusionXLPipeline.from_single_file(
                str(model_path),
                torch_dtype=torch_dtype,
                use_safetensors=use_safetensors,
                variant=variant,
                low_cpu_mem_usage=low_cpu_mem_usage
            )
            print("SDXL pipeline loaded successfully")
            
        except Exception as sdxl_error:
            print(f"SDXL pipeline failed: {sdxl_error}")
            print("Falling back to AutoPipeline for broader compatibility...")
            
            try:
                # Fallback a StableDiffusionPipeline per modelli SD 1.5
                print("Trying StableDiffusionPipeline (SD 1.5)...")
                
                # Check if this is Anima model and load external components
                if "anima" in model_path.name.lower():
                    print("Detected Anima model, loading external components...")
                    
                    # Load external text encoder and VAE for Anima
                    from transformers import AutoTokenizer
                    from diffusers import AutoencoderKL
                    
                    try:
                        # Try to load external text encoder
                        text_encoder_path = Path("models/text_encoders/split_files/text_encoders/qwen_3_06b_base.safetensors")
                        if text_encoder_path.exists():
                            print("Loading external text encoder for Anima...")
                            text_encoder = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B")
                            # Note: For Anima, we might need to use a compatible text encoder
                        else:
                            print("External text encoder not found, using default...")
                            text_encoder = None
                            
                        # Try to load external VAE
                        vae_path = Path("models/vae/split_files/vae/qwen_image_vae.safetensors")
                        if vae_path.exists():
                            print("Loading external VAE for Anima...")
                            vae = AutoencoderKL.from_single_file(str(vae_path), torch_dtype=torch_dtype)
                        else:
                            print("External VAE not found, using default...")
                            vae = None
                            
                    except Exception as component_error:
                        print(f"Failed to load external components: {component_error}")
                        text_encoder = None
                        vae = None
                
                pipeline = StableDiffusionPipeline.from_single_file(
                    str(model_path),
                    torch_dtype=torch_dtype,
                    use_safetensors=use_safetensors,
                    low_cpu_mem_usage=low_cpu_mem_usage,
                    text_encoder=text_encoder if 'text_encoder' in locals() else None,
                    vae=vae if 'vae' in locals() else None
                )
                print("StableDiffusionPipeline loaded successfully")
                
            except Exception as sd15_error:
                print(f"StableDiffusionPipeline also failed: {sd15_error}")
                print("Trying AutoPipeline as last resort...")
                
                try:
                    # Fallback finale a AutoPipeline
                    pipeline = AutoPipelineForText2Image.from_pretrained(
                        str(model_path),
                        torch_dtype=torch_dtype,
                        use_safetensors=use_safetensors,
                        low_cpu_mem_usage=low_cpu_mem_usage
                    )
                    print("AutoPipeline loaded successfully")
                    
                except Exception as auto_error:
                    print(f"AutoPipeline also failed: {auto_error}")
                    raise Exception(f"Failed to load model with all pipeline types:\nSDXL Error: {sdxl_error}\nSD 1.5 Error: {sd15_error}\nAutoPipeline Error: {auto_error}")
                
                    
        # Cache the loaded model
        self._loaded_models[cache_key] = pipeline
        
        print(f"Model loaded successfully: {model_path.name}")
        return pipeline
    
    def load_img2img_pipeline(
        self,
        model_path: Union[str, Path],
        torch_dtype: torch.dtype = torch.float16
    ) -> AutoPipelineForImage2Image:
        """Load image-to-image pipeline"""
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        print(f"Loading img2img pipeline: {model_path.name}")
        
        pipeline = AutoPipelineForImage2Image.from_single_file(
            str(model_path),
            torch_dtype=torch_dtype
        )
        
        return pipeline
    
    def load_inpainting_pipeline(
        self,
        model_path: Union[str, Path],
        torch_dtype: torch.dtype = torch.float16
    ) -> AutoPipelineForInpainting:
        """Load inpainting pipeline"""
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        print(f"Loading inpainting pipeline: {model_path.name}")
        
        pipeline = AutoPipelineForInpainting.from_single_file(
            str(model_path),
            torch_dtype=torch_dtype
        )
        
        return pipeline
    
    def unload_model(self, model_path: Union[str, Path]):
        """Unload model from cache"""
        cache_key = str(Path(model_path))
        if cache_key in self._loaded_models:
            del self._loaded_models[cache_key]
            torch.cuda.empty_cache()
            gc.collect()
            print(f"Unloaded model: {Path(model_path).name}")
    
    def clear_cache(self):
        """Clear all cached models"""
        self._loaded_models.clear()
        torch.cuda.empty_cache()
        gc.collect()
        print("Cleared all model caches")
    
    def get_cache_info(self) -> dict:
        """Get information about cached models"""
        return {
            'cached_models': list(self._loaded_models.keys()),
            'cache_count': len(self._loaded_models),
            'device': self._current_device
        }
    
    def validate_model_path(self, model_path: Union[str, Path]) -> bool:
        """Validate model file exists and is supported"""
        model_path = Path(model_path)
        
        if not model_path.exists():
            return False
        
        supported_extensions = ['.safetensors', '.ckpt']
        return model_path.suffix.lower() in supported_extensions
