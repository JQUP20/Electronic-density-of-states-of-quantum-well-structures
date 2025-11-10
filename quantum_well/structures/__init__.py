"""
Quantum Well Structure Definitions

量子阱结构定义模块
"""

from .materials import Material, MATERIAL_DATABASE
from .quantum_well import QuantumWell
from .superlattice import Superlattice

__all__ = ['Material', 'MATERIAL_DATABASE', 'QuantumWell', 'Superlattice']
