"""
Quantum Well structure definition and calculations.

量子阱结构定义与计算。
"""

import numpy as np
from typing import Optional, Tuple, List
from .materials import Material, get_material


class QuantumWell:
    """
    Represents a quantum well structure with well and barrier materials.

    表示具有阱层和势垒材料的量子阱结构。

    Attributes:
        well_material: Material in the well region (阱区材料)
        barrier_material: Material in the barrier regions (势垒区材料)
        well_width: Width of the well in nm (阱宽，单位纳米)
        barrier_width: Width of barriers in nm (势垒宽，单位纳米)
        num_wells: Number of wells (阱数量)
    """

    def __init__(
        self,
        well_material: str,
        barrier_material: str,
        well_width: float,
        barrier_width: float,
        num_wells: int = 1,
    ):
        """
        Initialize a quantum well structure.

        初始化量子阱结构。

        Args:
            well_material: Name of well material (e.g., 'GaAs')
            barrier_material: Name of barrier material (e.g., 'Al0.3Ga0.7As')
            well_width: Width of well in nm
            barrier_width: Width of barrier in nm
            num_wells: Number of quantum wells
        """
        self.well_material = get_material(well_material)
        self.barrier_material = get_material(barrier_material)
        self.well_width = well_width  # nm
        self.barrier_width = barrier_width  # nm
        self.num_wells = num_wells

    def __repr__(self) -> str:
        return (
            f"QuantumWell({self.well_material.name}/{self.barrier_material.name}, "
            f"Lw={self.well_width}nm, Lb={self.barrier_width}nm, N={self.num_wells})"
        )

    @property
    def total_width(self) -> float:
        """Total structure width in nm (总宽度)"""
        return self.num_wells * self.well_width + (self.num_wells + 1) * self.barrier_width

    def conduction_band_offset(self) -> float:
        """
        Conduction band offset between well and barrier in eV.

        导带偏移量（单位eV）。

        Returns:
            Energy offset in eV (positive means barrier is higher)
        """
        return self.well_material.conduction_band_offset(self.barrier_material)

    def valence_band_offset(self) -> float:
        """
        Valence band offset between well and barrier in eV.

        价带偏移量（单位eV）。

        Returns:
            Energy offset in eV
        """
        return self.well_material.valence_band_offset(self.barrier_material)

    def energy_levels(
        self,
        num_levels: int = 5,
        band_type: str = 'conduction'
    ) -> np.ndarray:
        """
        Calculate quantized energy levels in the quantum well.

        计算量子阱中的量子化能级。

        Uses the infinite square well approximation for simplicity.
        For more accurate results, use the DFT calculator.

        使用无限深方阱近似。更精确的结果请使用DFT计算器。

        Args:
            num_levels: Number of energy levels to calculate
            band_type: 'conduction' or 'valence'

        Returns:
            Array of energy levels in eV
        """
        # Constants
        hbar = 1.054571817e-34  # J*s
        m_e = 9.1093837015e-31  # kg
        eV = 1.602176634e-19  # J

        # Get effective mass
        if band_type == 'conduction':
            m_star = self.well_material.effective_mass_e * m_e
            V0 = self.conduction_band_offset()
        else:
            m_star = self.well_material.effective_mass_h * m_e
            V0 = self.valence_band_offset()

        # Well width in meters
        L = self.well_width * 1e-9

        # Calculate energy levels using particle in a box formula
        # E_n = (n^2 * π^2 * ℏ^2) / (2 * m* * L^2)
        n = np.arange(1, num_levels + 1)
        energies = (n**2 * np.pi**2 * hbar**2) / (2 * m_star * L**2)
        energies = energies / eV  # Convert to eV

        # Check if energies exceed barrier height (finite well)
        if V0 > 0:
            energies = energies[energies < V0]

        return energies

    def get_potential_profile(
        self,
        num_points: int = 1000,
        band_type: str = 'conduction'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the potential energy profile across the structure.

        获取整个结构的势能分布。

        Args:
            num_points: Number of spatial points
            band_type: 'conduction' or 'valence'

        Returns:
            Tuple of (positions in nm, potential in eV)
        """
        total_width = self.total_width
        z = np.linspace(0, total_width, num_points)

        if band_type == 'conduction':
            V0 = self.conduction_band_offset()
        else:
            V0 = self.valence_band_offset()

        # Create potential profile
        V = np.zeros_like(z)
        current_pos = self.barrier_width

        for i in range(self.num_wells):
            # Set well region to 0, barrier to V0
            well_start = current_pos
            well_end = current_pos + self.well_width

            V[z < well_start] = V0
            V[(z >= well_start) & (z < well_end)] = 0
            V[z >= well_end] = V0

            current_pos = well_end + self.barrier_width

        return z, V

    def get_wavefunction(
        self,
        n: int = 1,
        num_points: int = 1000,
        band_type: str = 'conduction'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the wavefunction for the n-th energy level.

        获取第n个能级的波函数。

        Uses infinite square well approximation.

        Args:
            n: Quantum number (1, 2, 3, ...)
            num_points: Number of spatial points
            band_type: 'conduction' or 'valence'

        Returns:
            Tuple of (positions in nm, wavefunction amplitude)
        """
        L = self.well_width
        z = np.linspace(0, L, num_points)

        # Infinite square well wavefunction
        psi = np.sqrt(2/L) * np.sin(n * np.pi * z / L)

        return z, psi

    def to_dict(self) -> dict:
        """
        Convert quantum well to dictionary for serialization.

        将量子阱转换为字典用于序列化。

        Returns:
            Dictionary representation
        """
        return {
            'well_material': self.well_material.name,
            'barrier_material': self.barrier_material.name,
            'well_width': self.well_width,
            'barrier_width': self.barrier_width,
            'num_wells': self.num_wells,
            'conduction_band_offset': self.conduction_band_offset(),
            'valence_band_offset': self.valence_band_offset(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'QuantumWell':
        """
        Create quantum well from dictionary.

        从字典创建量子阱。

        Args:
            data: Dictionary with quantum well parameters

        Returns:
            QuantumWell object
        """
        return cls(
            well_material=data['well_material'],
            barrier_material=data['barrier_material'],
            well_width=data['well_width'],
            barrier_width=data['barrier_width'],
            num_wells=data['num_wells'],
        )

    def plot(self, show_wavefunctions: bool = True, num_levels: int = 3):
        """
        Plot the quantum well potential and energy levels.

        绘制量子阱势能和能级。

        Args:
            show_wavefunctions: Whether to show wavefunctions
            num_levels: Number of energy levels to show
        """
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))

        # Plot potential
        z, V = self.get_potential_profile()
        ax.plot(z, V, 'k-', linewidth=2, label='Potential')

        # Plot energy levels
        energies = self.energy_levels(num_levels=num_levels)
        for i, E in enumerate(energies):
            ax.axhline(E, color='r', linestyle='--', alpha=0.7,
                      label=f'E_{i+1} = {E:.3f} eV' if i < 3 else '')

            # Plot wavefunctions
            if show_wavefunctions and i < num_levels:
                z_psi, psi = self.get_wavefunction(n=i+1)
                # Scale and shift wavefunction for visualization
                psi_scaled = psi * 0.1 * (V.max() - V.min()) + E
                # Center wavefunction in the well
                z_psi_centered = z_psi + self.barrier_width
                ax.plot(z_psi_centered, psi_scaled, alpha=0.6)

        ax.set_xlabel('Position (nm)', fontsize=12)
        ax.set_ylabel('Energy (eV)', fontsize=12)
        ax.set_title(f'{self.well_material.name}/{self.barrier_material.name} Quantum Well', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig
