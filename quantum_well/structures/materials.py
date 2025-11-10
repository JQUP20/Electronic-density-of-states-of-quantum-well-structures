"""
Material properties database for semiconductor materials used in quantum wells.

半导体材料属性数据库，用于量子阱结构。
"""

import numpy as np
from typing import Dict, Optional, Tuple


class Material:
    """
    Represents a semiconductor material with its physical properties.

    表示具有物理属性的半导体材料。

    Attributes:
        name: Material name (材料名称)
        band_gap: Band gap energy in eV (带隙能量，单位eV)
        effective_mass_e: Electron effective mass in units of m_e (电子有效质量)
        effective_mass_h: Hole effective mass in units of m_e (空穴有效质量)
        lattice_constant: Lattice constant in Angstroms (晶格常数，单位埃)
        dielectric_constant: Static dielectric constant (静态介电常数)
        refractive_index: Refractive index at 589nm (折射率@589nm)
    """

    def __init__(
        self,
        name: str,
        band_gap: float,
        effective_mass_e: float,
        effective_mass_h: float,
        lattice_constant: float,
        dielectric_constant: float,
        refractive_index: float,
        electron_affinity: Optional[float] = None,
    ):
        self.name = name
        self.band_gap = band_gap
        self.effective_mass_e = effective_mass_e
        self.effective_mass_h = effective_mass_h
        self.lattice_constant = lattice_constant
        self.dielectric_constant = dielectric_constant
        self.refractive_index = refractive_index
        self.electron_affinity = electron_affinity

    def __repr__(self) -> str:
        return f"Material({self.name}, Eg={self.band_gap:.3f}eV)"

    def conduction_band_offset(self, other: 'Material') -> float:
        """
        Calculate conduction band offset between two materials.

        计算两种材料之间的导带偏移。

        Args:
            other: Another material

        Returns:
            Conduction band offset in eV (正值表示当前材料的导带较高)
        """
        if self.electron_affinity is None or other.electron_affinity is None:
            # Use simple approximation: 60% of band gap difference goes to conduction band
            delta_Eg = other.band_gap - self.band_gap
            return 0.6 * delta_Eg
        else:
            return other.electron_affinity - self.electron_affinity

    def valence_band_offset(self, other: 'Material') -> float:
        """
        Calculate valence band offset between two materials.

        计算两种材料之间的价带偏移。

        Args:
            other: Another material

        Returns:
            Valence band offset in eV
        """
        delta_Eg = other.band_gap - self.band_gap
        delta_Ec = self.conduction_band_offset(other)
        return delta_Eg - delta_Ec


# Material database with common III-V semiconductors
# 常见III-V族半导体材料数据库
MATERIAL_DATABASE: Dict[str, Material] = {
    'GaAs': Material(
        name='GaAs',
        band_gap=1.424,
        effective_mass_e=0.067,
        effective_mass_h=0.45,
        lattice_constant=5.6533,
        dielectric_constant=12.9,
        refractive_index=3.5,
        electron_affinity=4.07,
    ),
    'AlAs': Material(
        name='AlAs',
        band_gap=2.168,
        effective_mass_e=0.15,
        effective_mass_h=0.5,
        lattice_constant=5.6605,
        dielectric_constant=10.06,
        refractive_index=2.9,
        electron_affinity=3.5,
    ),
    'InAs': Material(
        name='InAs',
        band_gap=0.354,
        effective_mass_e=0.023,
        effective_mass_h=0.41,
        lattice_constant=6.0583,
        dielectric_constant=15.15,
        refractive_index=3.5,
        electron_affinity=4.9,
    ),
    'InP': Material(
        name='InP',
        band_gap=1.344,
        effective_mass_e=0.077,
        effective_mass_h=0.6,
        lattice_constant=5.8687,
        dielectric_constant=12.5,
        refractive_index=3.1,
        electron_affinity=4.38,
    ),
    'GaP': Material(
        name='GaP',
        band_gap=2.261,
        effective_mass_e=0.13,
        effective_mass_h=0.6,
        lattice_constant=5.4505,
        dielectric_constant=11.1,
        refractive_index=3.0,
        electron_affinity=3.8,
    ),
    'GaN': Material(
        name='GaN',
        band_gap=3.4,
        effective_mass_e=0.20,
        effective_mass_h=0.8,
        lattice_constant=3.189,
        dielectric_constant=9.5,
        refractive_index=2.3,
        electron_affinity=4.1,
    ),
    'AlN': Material(
        name='AlN',
        band_gap=6.2,
        effective_mass_e=0.33,
        effective_mass_h=1.0,
        lattice_constant=3.112,
        dielectric_constant=8.5,
        refractive_index=2.1,
        electron_affinity=0.6,
    ),
    'InN': Material(
        name='InN',
        band_gap=0.7,
        effective_mass_e=0.11,
        effective_mass_h=0.65,
        lattice_constant=3.545,
        dielectric_constant=15.3,
        refractive_index=2.9,
        electron_affinity=5.8,
    ),
}


def get_material(name: str) -> Material:
    """
    Get material from database by name.

    从数据库中按名称获取材料。

    Args:
        name: Material name or formula (e.g., 'GaAs' or 'Al0.3Ga0.7As')

    Returns:
        Material object

    Raises:
        ValueError: If material not found
    """
    # Handle ternary alloys like AlxGa(1-x)As
    if 'Al' in name and 'Ga' in name and 'As' in name:
        return create_alxga1x_as(name)
    elif 'In' in name and 'Ga' in name and 'As' in name:
        return create_inxga1x_as(name)
    elif 'Al' in name and 'Ga' in name and 'N' in name:
        return create_alxga1x_n(name)
    elif name in MATERIAL_DATABASE:
        return MATERIAL_DATABASE[name]
    else:
        raise ValueError(f"Material '{name}' not found in database")


def create_alxga1x_as(name: str) -> Material:
    """
    Create AlxGa(1-x)As ternary alloy material.

    创建AlxGa(1-x)As三元合金材料。

    Args:
        name: Material formula like 'Al0.3Ga0.7As' or 'AlGaAs'

    Returns:
        Material object with interpolated properties
    """
    # Parse Al fraction
    if name == 'AlGaAs':
        x = 0.3  # Default composition
    else:
        # Extract x from Al{x}Ga{1-x}As format
        import re
        match = re.search(r'Al([\d.]+)', name)
        if match:
            x = float(match.group(1))
        else:
            x = 0.3

    # Linear interpolation for most properties (Vegard's law)
    gaas = MATERIAL_DATABASE['GaAs']
    alas = MATERIAL_DATABASE['AlAs']

    # Band gap has bowing parameter
    bowing_parameter = 0.37
    band_gap = x * alas.band_gap + (1-x) * gaas.band_gap - x * (1-x) * bowing_parameter

    return Material(
        name=f'Al{x:.2f}Ga{1-x:.2f}As',
        band_gap=band_gap,
        effective_mass_e=x * alas.effective_mass_e + (1-x) * gaas.effective_mass_e,
        effective_mass_h=x * alas.effective_mass_h + (1-x) * gaas.effective_mass_h,
        lattice_constant=x * alas.lattice_constant + (1-x) * gaas.lattice_constant,
        dielectric_constant=x * alas.dielectric_constant + (1-x) * gaas.dielectric_constant,
        refractive_index=x * alas.refractive_index + (1-x) * gaas.refractive_index,
        electron_affinity=x * alas.electron_affinity + (1-x) * gaas.electron_affinity,
    )


def create_inxga1x_as(name: str) -> Material:
    """
    Create InxGa(1-x)As ternary alloy material.

    创建InxGa(1-x)As三元合金材料。
    """
    import re
    match = re.search(r'In([\d.]+)', name)
    if match:
        x = float(match.group(1))
    else:
        x = 0.3

    gaas = MATERIAL_DATABASE['GaAs']
    inas = MATERIAL_DATABASE['InAs']

    bowing_parameter = 0.477
    band_gap = x * inas.band_gap + (1-x) * gaas.band_gap - x * (1-x) * bowing_parameter

    return Material(
        name=f'In{x:.2f}Ga{1-x:.2f}As',
        band_gap=band_gap,
        effective_mass_e=x * inas.effective_mass_e + (1-x) * gaas.effective_mass_e,
        effective_mass_h=x * inas.effective_mass_h + (1-x) * gaas.effective_mass_h,
        lattice_constant=x * inas.lattice_constant + (1-x) * gaas.lattice_constant,
        dielectric_constant=x * inas.dielectric_constant + (1-x) * gaas.dielectric_constant,
        refractive_index=x * inas.refractive_index + (1-x) * gaas.refractive_index,
        electron_affinity=x * inas.electron_affinity + (1-x) * gaas.electron_affinity,
    )


def create_alxga1x_n(name: str) -> Material:
    """
    Create AlxGa(1-x)N ternary alloy material.

    创建AlxGa(1-x)N三元合金材料。
    """
    import re
    match = re.search(r'Al([\d.]+)', name)
    if match:
        x = float(match.group(1))
    else:
        x = 0.3

    gan = MATERIAL_DATABASE['GaN']
    aln = MATERIAL_DATABASE['AlN']

    bowing_parameter = 1.0
    band_gap = x * aln.band_gap + (1-x) * gan.band_gap - x * (1-x) * bowing_parameter

    return Material(
        name=f'Al{x:.2f}Ga{1-x:.2f}N',
        band_gap=band_gap,
        effective_mass_e=x * aln.effective_mass_e + (1-x) * gan.effective_mass_e,
        effective_mass_h=x * aln.effective_mass_h + (1-x) * gan.effective_mass_h,
        lattice_constant=x * aln.lattice_constant + (1-x) * gan.lattice_constant,
        dielectric_constant=x * aln.dielectric_constant + (1-x) * gan.dielectric_constant,
        refractive_index=x * aln.refractive_index + (1-x) * gan.refractive_index,
        electron_affinity=x * aln.electron_affinity + (1-x) * gan.electron_affinity,
    )
