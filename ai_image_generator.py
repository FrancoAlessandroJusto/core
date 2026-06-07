#!/usr/bin/env python3
"""
AI Image Generator - Main Controller
Central controller using modular components for all generation modes
"""

import sys
from pathlib import Path
from typing import Optional, Dict, Any

# Add components to path
sys.path.append(str(Path(__file__).parent / "components"))

from model_loader import ModelLoader
from config_manager import ConfigManager, GenerationConfig
from pipeline_factory import PipelineFactory

class AIImageGenerator:
    """Main controller for AI image generation using modular architecture"""
    
    def __init__(self):
        self.model_loader = ModelLoader()
        self.config_manager = ConfigManager()
        self.pipeline_factory = PipelineFactory(self.model_loader)
        self.hardware_type = None
        self._current_pipeline = None
    
    def initialize(self):
        """Initialize the generator with hardware detection"""
        print("=== AI Image Generator Initialization ===")
        
        # Detect hardware
        self.hardware_type = self.config_manager.detect_hardware()
        print(f"Hardware detected: {self.hardware_type}")
        
        # Print system info
        self.config_manager.print_hardware_info()
        
        print("Initialization complete")
        return True
    
    def generate_single_image(self, **kwargs) -> Dict[str, Any]:
        """
        Generate a single image
        
        Args:
            **kwargs: Generation parameters (prompt, negative, steps, etc.)
            
        Returns:
            Dictionary with generation results
        """
        print("=== Single Image Generation ===")
        
        # Create configuration
        config = self.config_manager.get_generation_config(**kwargs)
        
        # Validate configuration
        if not self.config_manager.validate_config(config):
            raise ValueError("Invalid configuration")
        
        # Create pipeline
        self._current_pipeline = self.pipeline_factory.create_txt2img_pipeline(
            config, 
            self.hardware_type
        )
        
        # Generate image
        return self._execute_generation(config)
    
    def generate_batch_images(self, **kwargs) -> Dict[str, Any]:
        """
        Generate multiple images in batch
        
        Args:
            **kwargs: Generation parameters including batch_size
            
        Returns:
            Dictionary with batch generation results
        """
        print("=== Batch Image Generation ===")
        
        # Create configuration
        config = self.config_manager.get_generation_config(**kwargs)
        
        # Validate configuration
        if not self.config_manager.validate_config(config):
            raise ValueError("Invalid configuration")
        
        # Create pipeline (reuse for all images)
        self._current_pipeline = self.pipeline_factory.create_txt2img_pipeline(
            config, 
            self.hardware_type
        )
        
        # Generate batch
        return self._execute_batch_generation(config)
    
    def generate_img2img(self, image_path: str, **kwargs) -> Dict[str, Any]:
        """
        Generate image from image (img2img)
        
        Args:
            image_path: Path to input image
            **kwargs: Generation parameters
            
        Returns:
            Dictionary with generation results
        """
        print("=== Image-to-Image Generation ===")
        
        # Create configuration
        config = self.config_manager.get_generation_config(**kwargs)
        
        # Validate configuration
        if not self.config_manager.validate_config(config):
            raise ValueError("Invalid configuration")
        
        # Create img2img pipeline
        self._current_pipeline = self.pipeline_factory.create_img2img_pipeline(
            config, 
            self.hardware_type
        )
        
        # Generate image
        return self._execute_img2img_generation(image_path, config)
    
    def get_hardware_info(self) -> Dict[str, Any]:
        """Get hardware detection information"""
        return {
            'hardware_type': self.hardware_type,
            'cuda_available': self.config_manager.detect_hardware() != 'cpu',
            'optimization_config': self.config_manager.get_optimization_config(self.hardware_type)
        }
    
    def get_available_schedulers(self) -> list:
        """Get list of available schedulers"""
        return self.pipeline_factory.get_available_schedulers()
    
    def get_model_cache_info(self) -> Dict[str, Any]:
        """Get model cache information"""
        return self.model_loader.get_cache_info()
    
    def cleanup(self):
        """Cleanup resources and clear caches"""
        if self._current_pipeline:
            del self._current_pipeline
            self._current_pipeline = None
        
        self.model_loader.clear_cache()
        
        import torch
        import gc
        torch.cuda.empty_cache()
        gc.collect()
        
        print("Cleanup completed")
    
    def _execute_generation(self, config: GenerationConfig) -> Dict[str, Any]:
        """Execute single image generation"""
        import torch
        import time
        from datetime import datetime
        
        # Set seed
        if config.seed is not None:
            torch.manual_seed(config.seed)
        
        # Generate
        start_time = time.time()
        
        with torch.inference_mode():
            result = self._current_pipeline(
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
        
        # Return results
        return {
            'success': True,
            'output_path': output_path,
            'generation_time': generation_time,
            'steps_per_second': config.steps / generation_time,
            'config': config,
            'timestamp': datetime.now().isoformat()
        }
    
    def _execute_batch_generation(self, config: GenerationConfig) -> Dict[str, Any]:
        """Execute batch generation"""
        import torch
        import time
        import json
        from datetime import datetime
        
        batch_results = []
        batch_start_time = time.time()
        
        for i in range(config.batch_size):
            # Calculate seed
            seed = None
            if config.base_seed is not None:
                seed = config.base_seed + i
            
            # Set seed
            if seed is not None:
                torch.manual_seed(seed)
            
            # Generate image
            start_time = time.time()
            
            with torch.inference_mode():
                result = self._current_pipeline(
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
            output_path = self._save_image(image, config, seed, i+1)
            
            batch_results.append({
                'image_number': i+1,
                'seed': seed,
                'generation_time': generation_time,
                'output_path': output_path
            })
        
        batch_time = time.time() - batch_start_time
        
        # Save batch summary
        summary_path = self._save_batch_summary(batch_results, batch_time, config)
        
        return {
            'success': True,
            'batch_size': config.batch_size,
            'total_time': batch_time,
            'average_time': batch_time / config.batch_size,
            'results': batch_results,
            'summary_path': summary_path,
            'timestamp': datetime.now().isoformat()
        }
    
    def _execute_img2img_generation(self, image_path: str, config: GenerationConfig) -> Dict[str, Any]:
        """Execute img2img generation"""
        from PIL import Image
        import torch
        import time
        from datetime import datetime
        
        # Load input image
        input_image = Image.open(image_path)
        
        # Generate
        start_time = time.time()
        
        with torch.inference_mode():
            result = self._current_pipeline(
                prompt=config.prompt,
                negative_prompt=config.negative_prompt,
                image=input_image,
                strength=0.8,  # Default strength
                num_inference_steps=config.steps,
                guidance_scale=config.guidance_scale,
                num_images_per_prompt=1
            )
        
        generation_time = time.time() - start_time
        
        # Save image
        image = result.images[0]
        output_path = self._save_image(image, config)
        
        return {
            'success': True,
            'output_path': output_path,
            'input_image': image_path,
            'generation_time': generation_time,
            'config': config,
            'timestamp': datetime.now().isoformat()
        }
    
    def _save_image(self, image, config: GenerationConfig, seed: Optional[int] = None, batch_num: Optional[int] = None) -> str:
        """Save image with appropriate filename"""
        from datetime import datetime
        
        # Create output directory
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate filename
        timestamp = int(datetime.now().timestamp())
        
        if batch_num is not None:
            # Batch image
            filename = f"batch_{batch_num:02d}_seed_{seed}_{timestamp}.png"
        elif config.output_name:
            # Custom name
            filename = f"{config.output_name}_{timestamp}.png"
        else:
            # Default name
            filename = f"generated_{timestamp}.png"
        
        output_path = output_dir / filename
        
        # Save image
        image.save(output_path)
        
        return str(output_path)
    
    def _save_batch_summary(self, results: list, batch_time: float, config: GenerationConfig) -> str:
        """Save batch summary"""
        from datetime import datetime
        
        summary = {
            'batch_info': {
                'timestamp': datetime.now().isoformat(),
                'prompt': config.prompt,
                'batch_size': config.batch_size,
                'base_seed': config.base_seed,
                'hardware_type': self.hardware_type
            },
            'performance': {
                'total_time': batch_time,
                'average_time': batch_time / config.batch_size
            },
            'results': results
        }
        
        # Save summary
        output_dir = Path(config.output_dir)
        timestamp = int(datetime.now().timestamp())
        summary_path = output_dir / f"batch_summary_{timestamp}.json"
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        return str(summary_path)
