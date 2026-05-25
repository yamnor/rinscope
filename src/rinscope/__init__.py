"""Residue interaction network analysis package."""

from .config import InteractionConfig
from .pipeline import AnalysisResult, analyze_structure

__all__ = ["AnalysisResult", "InteractionConfig", "analyze_structure"]

