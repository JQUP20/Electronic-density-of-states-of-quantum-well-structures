"""
Superlattice structure (multiple coupled quantum wells).

超晶格结构（多个耦合量子阱）。
"""

import numpy as np
from typing import List, Tuple
from .quantum_well import QuantumWell


class Superlattice:
    """
    Represents a superlattice structure with multiple quantum wells.

    表示具有多个量子阱的超晶格结构。

    A superlattice consists of alternating layers that create a periodic
    potential, leading to the formation of minibands.

    超晶格由交替层组成，形成周期性势场，导致迷你能带的形成。
    """

    def __init__(self, quantum_well: QuantumWell, num_periods: int):
        """
        Initialize a superlattice.

        初始化超晶格。

        Args:
            quantum_well: Base quantum well structure
            num_periods: Number of periods (quantum wells)
        """
        self.quantum_well = quantum_well
        self.num_periods = num_periods

    def __repr__(self) -> str:
        return f"Superlattice({self.quantum_well}, periods={self.num_periods})"

    @property
    def period(self) -> float:
        """Period length in nm (周期长度)"""
        return self.quantum_well.well_width + self.quantum_well.barrier_width

    @property
    def total_width(self) -> float:
        """Total superlattice width in nm (总宽度)"""
        return self.num_periods * self.period

    def miniband_structure(self, num_kpoints: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate miniband structure using the Kronig-Penney model.

        使用Kronig-Penney模型计算迷你能带结构。

        Args:
            num_kpoints: Number of k-points in the first Brillouin zone

        Returns:
            Tuple of (k-points in 1/nm, energies in eV)
        """
        # Constants
        hbar = 1.054571817e-34  # J*s
        m_e = 9.1093837015e-31  # kg
        eV = 1.602176634e-19  # J

        m_star = self.quantum_well.well_material.effective_mass_e * m_e
        V0 = self.quantum_well.conduction_band_offset() * eV  # Convert to J

        a = self.quantum_well.well_width * 1e-9  # Well width in m
        b = self.quantum_well.barrier_width * 1e-9  # Barrier width in m
        d = a + b  # Period

        # k-points in first Brillouin zone
        k = np.linspace(-np.pi/d, np.pi/d, num_kpoints)

        # This is a simplified model - for accurate results use DFT
        # Calculate approximate miniband energies
        n_bands = 5
        energies = np.zeros((num_kpoints, n_bands))

        for i, ki in enumerate(k):
            for n in range(n_bands):
                # Approximate energy using particle in a box + coupling
                E_n = (n + 1)**2 * np.pi**2 * hbar**2 / (2 * m_star * a**2)
                # Add dispersion from coupling
                coupling = 0.5 * V0 * np.exp(-2 * np.sqrt(2*m_star*V0) * b / hbar)
                E_k = E_n * (1 + coupling * np.cos(ki * d))
                energies[i, n] = E_k / eV  # Convert to eV

        return k * 1e-9, energies  # k in 1/nm, E in eV

    def get_potential_profile(self, num_points: int = 5000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the potential profile of the superlattice.

        获取超晶格的势能分布。

        Args:
            num_points: Number of spatial points

        Returns:
            Tuple of (positions in nm, potential in eV)
        """
        total_width = self.total_width
        z = np.linspace(0, total_width, num_points)
        V = np.zeros_like(z)

        V0 = self.quantum_well.conduction_band_offset()
        a = self.quantum_well.well_width
        b = self.quantum_well.barrier_width

        for i in range(self.num_periods):
            start = i * (a + b)
            # Well region: V = 0
            well_mask = (z >= start) & (z < start + a)
            V[well_mask] = 0
            # Barrier region: V = V0
            barrier_mask = (z >= start + a) & (z < start + a + b)
            V[barrier_mask] = V0

        return z, V

    def plot_miniband_structure(self):
        """
        Plot the miniband structure.

        绘制迷你能带结构。
        """
        import matplotlib.pyplot as plt

        k, E = self.miniband_structure()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Plot band structure
        for n in range(E.shape[1]):
            ax1.plot(k, E[:, n], 'b-', linewidth=2)

        ax1.set_xlabel('k (1/nm)', fontsize=12)
        ax1.set_ylabel('Energy (eV)', fontsize=12)
        ax1.set_title('Miniband Structure', fontsize=14)
        ax1.grid(True, alpha=0.3)

        # Plot potential profile
        z, V = self.get_potential_profile()
        ax2.plot(z, V, 'k-', linewidth=1)
        ax2.set_xlabel('Position (nm)', fontsize=12)
        ax2.set_ylabel('Energy (eV)', fontsize=12)
        ax2.set_title('Potential Profile', fontsize=14)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig
