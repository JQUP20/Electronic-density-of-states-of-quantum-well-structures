"""
Quantum Well Electronic Structure and Optical Response Package

This package combines deep learning models with DFT calculations to study
quantum well structures.

量子阱电子结构与光学响应软件包

本软件包结合深度学习模型与DFT计算来研究量子阱结构。
"""

__version__ = "0.1.0"
__author__ = "Quantum Well Research Team"

from quantum_well.structures import QuantumWell, Material
from quantum_well.dft import DFTCalculator, DOSCalculator
from quantum_well.ml import DOSPredictor, BandStructurePredictor
from quantum_well.optical import OpticalResponseCalculator

__all__ = [
    'QuantumWell',
    'Material',
    'DFTCalculator',
    'DOSCalculator',
    'DOSPredictor',
    'BandStructurePredictor',
    'OpticalResponseCalculator',
]
