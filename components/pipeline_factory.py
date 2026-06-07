#!/usr/bin/env python3
"""
Pipeline Factory Component
Creates and configures Stable Diffusion pipelines
"""

import torch
from typing import Optional, Dict, Any
from diffusers import (
    StableDiffusionXLPipeline,
    AutoPipelineForImage2Image,
    AutoPipelineForInpainting,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    DDIMScheduler,
    UniPCMultistepScheduler
)
from model_loader import ModelLoader
from config_manager import GenerationConfig
from optimization_strategy import apply_optimizations

class PipelineFactory:
    """Factory for creating optimized Stable Diffusion pipelines"""
    
    def __init__(self, model_loader: Optional[ModelLoader] = None):
        self.model_loader = model_loader or ModelLoader()
        self._scheduler_map = {
            'dpmpp_2m': DPMSolverMultistepScheduler,
            'euler_a': EulerAncestralDiscreteScheduler,
            'euler': EulerDiscreteScheduler,
            'ddim': DDIMScheduler,
            'unipc': UniPCMultistepScheduler
        }
    
    def create_txt2img_pipeline(
        self,
        config: GenerationConfig,
        hardware_type: str = 'default'
    ) -> StableDiffusionXLPipeline:
        """
        Create text-to-image pipeline with optimizations
        
        Args:
            config: Generation configuration
            hardware_type: Hardware type for optimizations
            
        Returns:
            Optimized SDXL pipeline
        """
        print("=== Creating Text-to-Image Pipeline ===")
        
        # Load model
        pipeline = self.model_loader.load_sdxl_model(
            model_path=config.model_path,
            torch_dtype=config.torch_dtype,
            use_safetensors=config.use_safetensors,
            variant=config.variant,
            low_cpu_mem_usage=config.low_cpu_mem_usage
        )
        
        # Configure scheduler
        pipeline = self._configure_scheduler(pipeline, config)
        
        # Apply optimizations
        pipeline = apply_optimizations(pipeline, hardware_type)
        
        print("Text-to-image pipeline created successfully")
        return pipeline
    
    def create_img2img_pipeline(
        self,
        config: GenerationConfig,
        hardware_type: str = 'default'
    ) -> AutoPipelineForImage2Image:
        """Create image-to-image pipeline"""
        print("=== Creating Image-to-Image Pipeline ===")
        
        pipeline = self.model_loader.load_img2img_pipeline(
            model_path=config.model_path,
            torch_dtype=config.torch_dtype
        )
        
        # Configure scheduler
        pipeline = self._configure_scheduler(pipeline, config)
        
        # Apply optimizations
        pipeline = apply_optimizations(pipeline, hardware_type)
        
        print("Image-to-image pipeline created successfully")
        return pipeline
    
    def create_inpainting_pipeline(
        self,
        config: GenerationConfig,
        hardware_type: str = 'default'
    ) -> AutoPipelineForInpainting:
        """Create inpainting pipeline"""
        print("=== Creating Inpainting Pipeline ===")
        
        pipeline = self.model_loader.load_inpainting_pipeline(
            model_path=config.model_path,
            torch_dtype=config.torch_dtype
        )
        
        # Configure scheduler
        pipeline = self._configure_scheduler(pipeline, config)
        
        # Apply optimizations
        pipeline = apply_optimizations(pipeline, hardware_type)
        
        print("Inpainting pipeline created successfully")
        return pipeline
    
    def create_pipeline(
        self,
        mode: str,
        config: GenerationConfig,
        hardware_type: str = 'default'
    ):
        """
        Create pipeline based on mode
        
        Args:
            mode: Generation mode ('txt2img', 'img2img', 'inpainting')
            config: Generation configuration
            hardware_type: Hardware type for optimizations
            
        Returns:
            Configured pipeline
        """
        if mode == 'txt2img':
            return self.create_txt2img_pipeline(config, hardware_type)
        elif mode == 'img2img':
            return self.create_img2img_pipeline(config, hardware_type)
        elif mode == 'inpainting':
            return self.create_inpainting_pipeline(config, hardware_type)
        else:
            raise ValueError(f"Unsupported mode: {mode}")
    
    def _configure_scheduler(self, pipeline, config: GenerationConfig):
        """Configure scheduler for pipeline"""
        scheduler_name = config.scheduler_name.lower()
        
        if scheduler_name in self._scheduler_map:
            scheduler_class = self._scheduler_map[scheduler_name]
            
            # Create scheduler with configuration
            if scheduler_name in ['dpmpp_2m', 'unipc']:
                # These schedulers support from_config
                pipeline.scheduler = scheduler_class.from_config(pipeline.scheduler.config)
                if config.use_karras_sigmas:
                    pipeline.scheduler.config.use_karras_sigmas = True
            else:
                # Basic schedulers
                pipeline.scheduler = scheduler_class()
        else:
            print(f"Unknown scheduler: {config.scheduler_name}, using default")
            pipeline.scheduler = DPMSolverMultistepScheduler()
        
        print(f"Scheduler configured: {type(pipeline.scheduler).__name__}")
        return pipeline
    
    def get_available_schedulers(self) -> list:
        """Get list of available schedulers"""
        return list(self._scheduler_map.keys())
    
    def validate_scheduler(self, scheduler_name: str) -> bool:
        """Validate scheduler name"""
        return scheduler_name.lower() in self._scheduler_map
    
    def get_pipeline_info(self, pipeline) -> Dict[str, Any]:
        """Get information about pipeline"""
        return {
            'pipeline_type': type(pipeline).__name__,
            'scheduler_type': type(pipeline.scheduler).__name__ if hasattr(pipeline, 'scheduler') else None,
            'device': str(next(pipeline.parameters()).device) if hasattr(pipeline, 'parameters') else None,
            'torch_dtype': pipeline.dtype if hasattr(pipeline, 'dtype') else None,
            'model_loaded': True
        }
