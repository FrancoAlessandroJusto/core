#!/usr/bin/env python3
"""
Configuration Manager Component
Handles all configuration logic for generation parameters
"""

import torch
from dataclasses import dataclass
from typing import Dict, Any, Optional
from pathlib import Path
import json

@dataclass
class GenerationConfig:
    """Configuration for image generation"""
    # Model settings
    model_path: str = "c:/Users/aless/Desktop/Generatore Immagini/models/checkpoints/waiIllustriousSDXL_v160.safetensors"
    
    # Generation parameters
    prompt: str = ""
    negative_prompt: str = ""
    steps: int = 20
    guidance_scale: float = 7.5
    width: int = 1024
    height: int = 1024
    seed: Optional[int] = None
    
    # Prompt enhancement settings
    enable_prompt_enhancement: bool = True
    custom_positive_prefix: Optional[str] = None
    custom_negative_prefix: Optional[str] = None
    
    # Prompt weighting settings
    enable_prompt_weighting: bool = True
    prompt_weighting_syntax: str = "automatic"  # "automatic", "manual", "disabled"
    
    # Technical settings
    torch_dtype: torch.dtype = torch.float16
    use_safetensors: bool = True
    variant: str = "fp16"
    low_cpu_mem_usage: bool = True
    
    # Scheduler settings
    scheduler_name: str = "DPMSolverMultistepScheduler"
    use_karras_sigmas: bool = False
    
    # Output settings
    output_dir: str = "outputs/generated"
    output_name: Optional[str] = None
    
    # Batch settings
    batch_size: int = 1
    base_seed: Optional[int] = None

@dataclass
class OptimizationConfig:
    """Configuration for hardware optimizations"""
    enable_cpu_offload: bool = True
    enable_vae_slicing: bool = True
    enable_attention_slicing: bool = False
    enable_xformers: bool = False
    enable_torch_compile: bool = False
    enable_model_cpu_offload: bool = True
    enable_sequential_cpu_offload: bool = False

class ConfigManager:
    """Centralized configuration management"""
    
    def __init__(self):
        self._hardware_configs = {
            'rtx5060': self._get_rtx5060_config(),
            'high_vram': self._get_high_vram_config(),
            'low_vram': self._get_low_vram_config(),
            'default': self._get_default_config()
        }
        
    def detect_hardware(self) -> str:
        """Detect hardware type for configuration selection"""
        if not torch.cuda.is_available():
            return 'cpu'
        
        gpu_name = torch.cuda.get_device_name(0).lower()
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        
        # RTX 5060 detection
        if 'rtx 5060' in gpu_name:
            return 'rtx5060'
        elif vram_gb >= 12:
            return 'high_vram'
        elif vram_gb >= 6:
            return 'low_vram'
        else:
            return 'cpu'
    
    def get_optimization_config(self, hardware_type: Optional[str] = None) -> OptimizationConfig:
        """Get optimization configuration for detected or specified hardware"""
        if hardware_type is None:
            hardware_type = self.detect_hardware()
        
        config = self._hardware_configs.get(hardware_type, self._hardware_configs['default'])
        
        print(f"Using optimization config for: {hardware_type}")
        print(f"CPU Offload: {config.enable_cpu_offload}")
        print(f"VAE Slicing: {config.enable_vae_slicing}")
        print(f"XFormers: {config.enable_xformers}")
        
        return config
    
    def get_generation_config(self, **kwargs) -> GenerationConfig:
        """Create generation config with defaults and overrides"""
        # Create config with defaults
        config = GenerationConfig()
        
        # Apply overrides
        for key, value in kwargs.items():
            if hasattr(config, key):
                setattr(config, key, value)
            else:
                print(f"Warning: Unknown config parameter: {key}")
        
        # Apply prompt enhancement if enabled
        if config.enable_prompt_enhancement:
            config.prompt = self._enhance_prompt(config.prompt, config.custom_positive_prefix)
            config.negative_prompt = self._enhance_negative_prompt(config.negative_prompt, config.custom_negative_prefix)
        
        # Apply prompt weighting if enabled
        if config.enable_prompt_weighting:
            config.prompt, config.negative_prompt = self._apply_prompt_weighting(config.prompt, config.negative_prompt, config.prompt_weighting_syntax)
        
        return config
    
    def _enhance_prompt(self, prompt: str, custom_prefix: Optional[str] = None) -> str:
        """Enhance prompt with quality prefixes"""
        if custom_prefix:
            positive_prefix = custom_prefix.strip()
        else:
            positive_prefix = "best quality, perfect quality, high resolution, detailed, masterpiece, professional"
        
        # Remove existing quality terms to avoid duplication
        quality_terms = ["best quality", "perfect quality", "high quality", "masterpiece", "detailed", "professional"]
        prompt_clean = prompt.lower()
        for term in quality_terms:
            prompt_clean = prompt_clean.replace(term.lower(), "")
        
        # Clean up extra spaces and commas
        prompt_clean = prompt_clean.replace(",,", ",").replace("  ", " ").strip()
        prompt_clean = prompt_clean.strip(", ").strip()
        
        # Combine prefix with user prompt
        if prompt_clean:
            enhanced_prompt = f"{positive_prefix}, {prompt_clean}"
        else:
            enhanced_prompt = positive_prefix
        
        return enhanced_prompt
    
    def _enhance_negative_prompt(self, negative_prompt: str, custom_prefix: Optional[str] = None) -> str:
        """Enhance negative prompt with quality prefixes"""
        if custom_prefix:
            negative_prefix = custom_prefix.strip()
        else:
            negative_prefix = "low quality, worst quality, blurry, bad anatomy, ugly, deformed, distorted, extra limbs, disfigured, missing limbs, artifacts, noise"
        
        # Remove existing negative quality terms to avoid duplication
        negative_terms = ["low quality", "worst quality", "bad quality", "blurry", "ugly", "deformed", "distorted", "artifacts", "noise"]
        negative_clean = negative_prompt.lower()
        for term in negative_terms:
            negative_clean = negative_clean.replace(term.lower(), "")
        
        # Clean up extra spaces and commas
        negative_clean = negative_clean.replace(",,", ",").replace("  ", " ").strip()
        negative_clean = negative_clean.strip(", ").strip()
        
        # Combine prefix with user negative prompt
        if negative_clean:
            enhanced_negative = f"{negative_prefix}, {negative_clean}"
        else:
            enhanced_negative = negative_prefix
        
        return enhanced_negative
    
    def _apply_prompt_weighting(self, prompt: str, negative_prompt: str, syntax: str = "automatic") -> tuple[str, str]:
        """Apply prompt weighting to both prompts"""
        if syntax == "disabled":
            return prompt, negative_prompt
            
        if syntax == "automatic":
            return self._apply_automatic_weighting(prompt, negative_prompt)
        elif syntax == "manual":
            return self._apply_manual_weighting(prompt, negative_prompt)
        else:
            return prompt, negative_prompt
    
    def _apply_automatic_weighting(self, prompt: str, negative_prompt: str) -> tuple[str, str]:
        """Apply automatic prompt weighting based on content analysis"""
        import re
        
        # Split prompt into components
        prompt_parts = [part.strip() for part in prompt.split(',')]
        negative_parts = [part.strip() for part in negative_prompt.split(',')]
        
        # Apply weights based on importance
        weighted_prompt_parts = []
        for i, part in enumerate(prompt_parts):
            if part:
                # Early parts get higher weight
                weight = 1.2 if i < 2 else 1.0
                if weight != 1.0:
                    weighted_prompt_parts.append(f"({part}:{weight})")
                else:
                    weighted_prompt_parts.append(part)
        
        # Apply negative weighting
        weighted_negative_parts = []
        for i, part in enumerate(negative_parts):
            if part:
                # Quality terms get higher negative weight
                quality_terms = ["low quality", "worst quality", "blurry", "ugly", "deformed"]
                weight = 1.5 if any(term in part.lower() for term in quality_terms) else 1.0
                if weight != 1.0:
                    weighted_negative_parts.append(f"({part}:{weight})")
                else:
                    weighted_negative_parts.append(part)
        
        return ', '.join(weighted_prompt_parts), ', '.join(weighted_negative_parts)
    
    def _apply_manual_weighting(self, prompt: str, negative_prompt: str) -> tuple[str, str]:
        """Apply manual prompt weighting from syntax like (term:weight)"""
        import re
        
        def parse_weights(text):
            """Parse and apply manual weights"""
            # Find all weighted terms like (term:weight)
            weighted_terms = re.findall(r'\(([^:]+):([0-9.]+)\)', text)
            
            # Replace weighted terms with proper syntax
            result = text
            for term, weight in weighted_terms:
                # Remove the original and add proper weighted version
                original_pattern = f'\({term}:{weight}\)'
                weighted_term = f'({term.strip()}:{float(weight)})'
                result = result.replace(original_pattern, weighted_term)
            
            return result
        
        return parse_weights(prompt), parse_weights(negative_prompt)
    
    def validate_config(self, config: GenerationConfig) -> bool:
        """Validate configuration parameters"""
        errors = []
        
        # Validate model path
        if not Path(config.model_path).exists():
            errors.append(f"Model path not found: {config.model_path}")
        
        # Validate dimensions
        if config.width % 64 != 0 or config.height % 64 != 0:
            errors.append(f"Dimensions must be multiples of 64: {config.width}x{config.height}")
        
        # Validate parameters
        if config.steps < 1:
            errors.append("Steps must be >= 1")
        
        if config.guidance_scale < 0:
            errors.append("Guidance scale must be >= 0")
        
        if config.batch_size < 1:
            errors.append("Batch size must be >= 1")
        
        if errors:
            print("Configuration validation errors:")
            for error in errors:
                print(f"  - {error}")
            return False
        
        return True
    
    def save_config(self, config: GenerationConfig, filepath: str):
        """Save configuration to file"""
        config_dict = {
            'model_path': config.model_path,
            'prompt': config.prompt,
            'negative_prompt': config.negative_prompt,
            'steps': config.steps,
            'guidance_scale': config.guidance_scale,
            'width': config.width,
            'height': config.height,
            'seed': config.seed,
            'scheduler_name': config.scheduler_name,
            'use_karras_sigmas': config.use_karras_sigmas,
            'output_dir': config.output_dir,
            'batch_size': config.batch_size,
            'base_seed': config.base_seed
        }
        
        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        print(f"Configuration saved to: {filepath}")
    
    def load_config(self, filepath: str) -> GenerationConfig:
        """Load configuration from file"""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        config = GenerationConfig(**config_dict)
        print(f"Configuration loaded from: {filepath}")
        return config
    
    def _get_rtx5060_config(self) -> OptimizationConfig:
        """RTX 5060 specific optimizations"""
        return OptimizationConfig(
            enable_cpu_offload=True,
            enable_vae_slicing=True,
            enable_attention_slicing=False,
            enable_xformers=False,  # Disable problematic optimizations
            enable_torch_compile=False,
            enable_model_cpu_offload=True,
            enable_sequential_cpu_offload=False
        )
    
    def _get_high_vram_config(self) -> OptimizationConfig:
        """High VRAM configuration (12GB+)"""
        return OptimizationConfig(
            enable_cpu_offload=False,
            enable_vae_slicing=True,
            enable_attention_slicing=False,
            enable_xformers=True,
            enable_torch_compile=False,
            enable_model_cpu_offload=False,
            enable_sequential_cpu_offload=False
        )
    
    def _get_low_vram_config(self) -> OptimizationConfig:
        """Low VRAM configuration (6-8GB)"""
        return OptimizationConfig(
            enable_cpu_offload=True,
            enable_vae_slicing=True,
            enable_attention_slicing=True,
            enable_xformers=False,
            enable_torch_compile=False,
            enable_model_cpu_offload=True,
            enable_sequential_cpu_offload=False
        )
    
    def _get_default_config(self) -> OptimizationConfig:
        """Default safe configuration"""
        return OptimizationConfig(
            enable_cpu_offload=True,
            enable_vae_slicing=True,
            enable_attention_slicing=False,
            enable_xformers=False,
            enable_torch_compile=False,
            enable_model_cpu_offload=True,
            enable_sequential_cpu_offload=False
        )
    
    def print_hardware_info(self):
        """Print hardware detection information"""
        print("=== Hardware Detection ===")
        print(f"CUDA Available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"VRAM: {vram_gb:.1f}GB")
            print(f"CUDA Version: {torch.version.cuda}")
            
            hardware_type = self.detect_hardware()
            print(f"Hardware Type: {hardware_type}")
        else:
            print("Using CPU only")
