#!/usr/bin/env python3
"""
Optimization Strategy Component
Handles hardware-specific optimizations for Stable Diffusion pipelines
"""

import torch
from abc import ABC, abstractmethod
from typing import Any, Optional
from diffusers import StableDiffusionXLPipeline
from config_manager import OptimizationConfig

class OptimizationStrategy(ABC):
    """Abstract base class for optimization strategies"""
    
    @abstractmethod
    def apply(self, pipeline: Any, config: OptimizationConfig) -> Any:
        """Apply optimizations to pipeline"""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Get strategy name"""
        pass

class RTX5060Optimization(OptimizationStrategy):
    """RTX 5060 specific optimizations"""
    
    def apply(self, pipeline: StableDiffusionXLPipeline, config: OptimizationConfig) -> StableDiffusionXLPipeline:
        """Apply RTX 5060 optimizations"""
        print("=== Applying RTX 5060 Optimizations ===")
        
        # CPU Offload (critical for 8GB VRAM)
        if config.enable_model_cpu_offload:
            pipeline.enable_model_cpu_offload()
            print("  Model CPU offload enabled")
        
        # VAE Slicing (memory efficient)
        if config.enable_vae_slicing:
            pipeline.vae.enable_slicing()
            print("  VAE slicing enabled")
        
        # Attention Slicing (if needed)
        if config.enable_attention_slicing:
            pipeline.enable_attention_slicing()
            print("  Attention slicing enabled")
        
        # XFormers (disabled for RTX 5060 compatibility)
        if config.enable_xformers:
            try:
                pipeline.enable_xformers_memory_efficient_attention()
                print("  XFormers memory efficient attention enabled")
            except Exception as e:
                print(f"  XFormers not available: {e}")
        else:
            print("  XFormers disabled (RTX 5060 compatibility)")
        
        # Torch Compile (disabled for stability)
        if config.enable_torch_compile:
            try:
                pipeline.unet = torch.compile(pipeline.unet, mode="reduce-overhead", fullgraph=True)
                print("  Torch compile enabled")
            except Exception as e:
                print(f"  Torch compile failed: {e}")
        else:
            print("  Torch compile disabled (stability)")
        
        return pipeline
    
    def get_name(self) -> str:
        return "RTX5060"

class HighVramOptimization(OptimizationStrategy):
    """High VRAM optimizations (12GB+)"""
    
    def apply(self, pipeline: StableDiffusionXLPipeline, config: OptimizationConfig) -> StableDiffusionXLPipeline:
        """Apply high VRAM optimizations"""
        print("=== Applying High VRAM Optimizations ===")
        
        # Keep model on GPU for maximum performance
        if not config.enable_model_cpu_offload:
            print("  Model kept on GPU (maximum performance)")
        
        # VAE Slicing (still beneficial)
        if config.enable_vae_slicing:
            pipeline.vae.enable_slicing()
            print("  VAE slicing enabled")
        
        # XFormers (enable for high VRAM)
        if config.enable_xformers:
            try:
                pipeline.enable_xformers_memory_efficient_attention()
                print("  XFormers memory efficient attention enabled")
            except Exception as e:
                print(f"  XFormers not available: {e}")
        
        # Torch Compile (enable for high VRAM)
        if config.enable_torch_compile:
            try:
                pipeline.unet = torch.compile(pipeline.unet, mode="reduce-overhead", fullgraph=True)
                print("  Torch compile enabled")
            except Exception as e:
                print(f"  Torch compile failed: {e}")
        
        return pipeline
    
    def get_name(self) -> str:
        return "HighVRAM"

class LowVramOptimization(OptimizationStrategy):
    """Low VRAM optimizations (6-8GB)"""
    
    def apply(self, pipeline: StableDiffusionXLPipeline, config: OptimizationConfig) -> StableDiffusionXLPipeline:
        """Apply low VRAM optimizations"""
        print("=== Applying Low VRAM Optimizations ===")
        
        # Aggressive CPU Offload
        if config.enable_model_cpu_offload:
            pipeline.enable_model_cpu_offload()
            print("  Model CPU offload enabled")
        
        # Sequential CPU Offload (if available)
        if config.enable_sequential_cpu_offload:
            try:
                pipeline.enable_sequential_cpu_offload()
                print("  Sequential CPU offload enabled")
            except Exception as e:
                print(f"  Sequential CPU offload failed: {e}")
        
        # VAE Slicing
        if config.enable_vae_slicing:
            pipeline.vae.enable_slicing()
            print("  VAE slicing enabled")
        
        # Attention Slicing
        if config.enable_attention_slicing:
            pipeline.enable_attention_slicing()
            print("  Attention slicing enabled")
        
        # Disable memory-intensive features
        print("  XFormers disabled (low VRAM)")
        print("  Torch compile disabled (low VRAM)")
        
        return pipeline
    
    def get_name(self) -> str:
        return "LowVRAM"

class DefaultOptimization(OptimizationStrategy):
    """Default safe optimizations"""
    
    def apply(self, pipeline: StableDiffusionXLPipeline, config: OptimizationConfig) -> StableDiffusionXLPipeline:
        """Apply default optimizations"""
        print("=== Applying Default Optimizations ===")
        
        # Safe defaults
        if config.enable_model_cpu_offload:
            pipeline.enable_model_cpu_offload()
            print("  Model CPU offload enabled")
        
        if config.enable_vae_slicing:
            pipeline.vae.enable_slicing()
            print("  VAE slicing enabled")
        
        print("  Using safe default configuration")
        
        return pipeline
    
    def get_name(self) -> str:
        return "Default"

class OptimizationFactory:
    """Factory for creating optimization strategies"""
    
    _strategies = {
        'rtx5060': RTX5060Optimization,
        'high_vram': HighVramOptimization,
        'low_vram': LowVramOptimization,
        'default': DefaultOptimization
    }
    
    @classmethod
    def create_strategy(cls, hardware_type: str) -> OptimizationStrategy:
        """Create optimization strategy for hardware type"""
        strategy_class = cls._strategies.get(hardware_type, DefaultOptimization)
        return strategy_class()
    
    @classmethod
    def get_available_strategies(cls) -> list:
        """Get list of available strategies"""
        return list(cls._strategies.keys())
    
    @classmethod
    def register_strategy(cls, name: str, strategy_class: type):
        """Register a custom optimization strategy"""
        if not issubclass(strategy_class, OptimizationStrategy):
            raise ValueError("Strategy must inherit from OptimizationStrategy")
        
        cls._strategies[name] = strategy_class
        print(f"Registered custom strategy: {name}")

def apply_optimizations(
    pipeline: StableDiffusionXLPipeline,
    hardware_type: str = 'default',
    custom_config: Optional[OptimizationConfig] = None
) -> StableDiffusionXLPipeline:
    """
    Apply optimizations to pipeline
    
    Args:
        pipeline: Pipeline to optimize
        hardware_type: Hardware type for strategy selection
        custom_config: Custom optimization config (overrides defaults)
    
    Returns:
        Optimized pipeline
    """
    strategy = OptimizationFactory.create_strategy(hardware_type)
    
    # Use custom config if provided, otherwise use defaults
    if custom_config is None:
        from config_manager import ConfigManager
        config_manager = ConfigManager()
        config = config_manager.get_optimization_config(hardware_type)
    else:
        config = custom_config
    
    print(f"Applying {strategy.get_name()} optimization strategy")
    return strategy.apply(pipeline, config)
