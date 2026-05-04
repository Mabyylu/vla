"""
PCAI Package Initialization
===========================
Predictive Coding Autoencoder with Active Inference
"""

from .predictive_coding import PredictiveCodingLayer, HierarchicalPredictiveCoder
from .active_inference import ActiveInferenceController, CuriosityDrivenExplorer

__version__ = "0.1.0"
__author__ = "PCAI Research"

__all__ = [
    "PredictiveCodingLayer",
    "HierarchicalPredictiveCoder", 
    "ActiveInferenceController",
    "CuriosityDrivenExplorer"
]
