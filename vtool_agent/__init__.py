"""
VTool Agent Package

A generic visual-tool agent framework extracted from VTool-R1 that can work with
different vision model backends (local Qwen, Fireworks, etc.) for document understanding.
"""

from .tools import VisualToolRegistry
from .agent_loop import run_visual_agent
from .backends.base import VisionBackend

__version__ = "0.1.0"
__all__ = ["VisualToolRegistry", "run_visual_agent", "VisionBackend"]
