"""
Density of States (DOS) calculations for quantum wells.

量子阱的态密度（DOS）计算。
"""

import numpy as np
from typing import Optional, Tuple
import matplotlib.pyplot as plt
from ..structures import QuantumWell


class DOS:
    """
    Represents the Density of States.

    表示态密度。

    Attributes:
        energies: Energy values in eV (能量值)
        dos: DOS values (态密度值)
        quantum_well: Associated quantum well structure
    """

    def __init__(
        self,
        energies: np.ndarray,
        dos: np.ndarray,
        quantum_well: Optional[QuantumWell] = None
    ):
        """
        Initialize DOS object.

        初始化DOS对象。

        Args:
            energies: Energy values in eV
            dos: DOS values (states/eV)
            quantum_well: Associated quantum well structure
        """
        self.energies = energies
        self.dos = dos
        self.quantum_well = quantum_well

    def plot(
        self,
        ax: Optional[plt.Axes] = None,
        show_levels: bool = True,
        **kwargs
    ) -> plt.Figure:
        """
        Plot the density of states.

        绘制态密度。

        Args:
            ax: Matplotlib axes (if None, creates new figure)
            show_levels: Whether to show quantized levels
            **kwargs: Additional plotting arguments

        Returns:
            Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        else:
            fig = ax.get_figure()

        # Plot DOS
        ax.plot(self.energies, self.dos, linewidth=2, **kwargs)

        # Mark quantized levels
        if show_levels and self.quantum_well is not None:
            E_levels = self.quantum_well.energy_levels(num_levels=5)
            for E in E_levels:
                ax.axvline(E, color='r', linestyle='--', alpha=0.5)

        ax.set_xlabel('Energy (eV)', fontsize=12)
        ax.set_ylabel('DOS (states/eV)', fontsize=12)
        if self.quantum_well is not None:
            title = f'DOS: {self.quantum_well.well_material.name}/{self.quantum_well.barrier_material.name}'
            ax.set_title(title, fontsize=14)
        else:
            ax.set_title('Density of States', fontsize=14)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    def integrate(self, E_min: float, E_max: float) -> float:
        """
        Integrate DOS over energy range to get number of states.

        在能量范围内积分DOS以获得态数量。

        Args:
            E_min: Lower energy bound in eV
            E_max: Upper energy bound in eV

        Returns:
            Number of states in the energy range
        """
        mask = (self.energies >= E_min) & (self.energies <= E_max)
        return np.trapz(self.dos[mask], self.energies[mask])

    def save(self, filename: str):
        """
        Save DOS to file.

        保存DOS到文件。

        Args:
            filename: Output filename (supports .npy, .txt, .csv)
        """
        if filename.endswith('.npy'):
            np.save(filename, np.column_stack([self.energies, self.dos]))
        elif filename.endswith('.txt') or filename.endswith('.csv'):
            delimiter = ',' if filename.endswith('.csv') else '\t'
            header = f"Energy (eV){delimiter}DOS (states/eV)"
            np.savetxt(
                filename,
                np.column_stack([self.energies, self.dos]),
                delimiter=delimiter,
                header=header
            )
        else:
            raise ValueError(f"Unsupported file format: {filename}")

    @classmethod
    def load(cls, filename: str) -> 'DOS':
        """
        Load DOS from file.

        从文件加载DOS。

        Args:
            filename: Input filename

        Returns:
            DOS object
        """
        if filename.endswith('.npy'):
            data = np.load(filename)
        elif filename.endswith('.txt') or filename.endswith('.csv'):
            delimiter = ',' if filename.endswith('.csv') else None
            data = np.loadtxt(filename, delimiter=delimiter)
        else:
            raise ValueError(f"Unsupported file format: {filename}")

        return cls(energies=data[:, 0], dos=data[:, 1])


class DOSCalculator:
    """
    Calculator for Density of States.

    态密度计算器。
    """

    def __init__(self, method: str = 'analytical', parameters: Optional[dict] = None):
        """
        Initialize DOS calculator.

        初始化DOS计算器。

        Args:
            method: Calculation method ('analytical', 'gpaw', etc.)
            parameters: Additional parameters
        """
        self.method = method
        self.parameters = parameters or {}

    def calculate(
        self,
        quantum_well: QuantumWell,
        energy_range: Optional[Tuple[float, float]] = None,
        num_points: int = 1000,
        broadening: float = 0.01
    ) -> DOS:
        """
        Calculate density of states for a quantum well.

        计算量子阱的态密度。

        Args:
            quantum_well: QuantumWell structure
            energy_range: (E_min, E_max) in eV
            num_points: Number of energy points
            broadening: Energy broadening in eV for delta functions

        Returns:
            DOS object
        """
        if self.method == 'analytical':
            return self._analytical_dos(quantum_well, energy_range, num_points, broadening)
        else:
            raise NotImplementedError(f"DOS calculation not implemented for {self.method}")

    def _analytical_dos(
        self,
        quantum_well: QuantumWell,
        energy_range: Optional[Tuple[float, float]],
        num_points: int,
        broadening: float
    ) -> DOS:
        """
        Calculate DOS using analytical 2D quantum well formula.

        使用解析的二维量子阱公式计算DOS。

        For a 2D quantum well, DOS is a step function at each subband edge.
        DOS_2D = m*/(π*ℏ²*A) per spin, where A is the area.

        Args:
            quantum_well: QuantumWell structure
            energy_range: Energy range in eV
            num_points: Number of energy points
            broadening: Gaussian broadening for delta functions

        Returns:
            DOS object
        """
        # Constants
        hbar = 1.054571817e-34  # J*s
        m_e = 9.1093837015e-31  # kg
        eV = 1.602176634e-19  # J

        # Effective mass
        m_star = quantum_well.well_material.effective_mass_e * m_e

        # Get energy levels
        E_levels = quantum_well.energy_levels(num_levels=10)

        # Set energy range
        if energy_range is None:
            E_min = 0
            E_max = max(E_levels) * 1.5 if len(E_levels) > 0 else 1.0
        else:
            E_min, E_max = energy_range

        energies = np.linspace(E_min, E_max, num_points)

        # Calculate 2D DOS
        # DOS_2D = m*/(π*ℏ²) per unit area per spin
        # For visualization, we use arbitrary area normalization
        A = (quantum_well.well_width * 1e-9) ** 2  # m^2
        dos_prefactor = m_star / (np.pi * hbar**2 * A * eV)  # states/eV

        # Initialize DOS
        dos = np.zeros_like(energies)

        # Add step function at each subband
        for E_n in E_levels:
            # Step function (broadened with Gaussian)
            step = 0.5 * (1 + np.tanh((energies - E_n) / broadening))
            dos += dos_prefactor * step

        return DOS(energies, dos, quantum_well)

    def calculate_2d_dos_with_dispersion(
        self,
        quantum_well: QuantumWell,
        energy_range: Optional[Tuple[float, float]] = None,
        num_points: int = 1000,
        num_kpoints: int = 1000
    ) -> DOS:
        """
        Calculate DOS by integrating over k-space with parabolic dispersion.

        通过在k空间上积分计算DOS，使用抛物线色散。

        Args:
            quantum_well: QuantumWell structure
            energy_range: Energy range in eV
            num_points: Number of energy points
            num_kpoints: Number of k-points for integration

        Returns:
            DOS object
        """
        # Constants
        hbar = 1.054571817e-34  # J*s
        m_e = 9.1093837015e-31  # kg
        eV = 1.602176634e-19  # J

        m_star = quantum_well.well_material.effective_mass_e * m_e
        E_levels = quantum_well.energy_levels(num_levels=10)

        if energy_range is None:
            E_min = 0
            E_max = max(E_levels) * 2 if len(E_levels) > 0 else 1.0
        else:
            E_min, E_max = energy_range

        energies = np.linspace(E_min, E_max, num_points)
        dos = np.zeros_like(energies)

        # Calculate k-space integral for each subband
        k_max = np.sqrt(2 * m_star * (E_max * eV)) / hbar
        k = np.linspace(0, k_max, num_kpoints)

        for E_n in E_levels:
            for i, E in enumerate(energies):
                if E > E_n:
                    # E = E_n + ℏ²k²/(2m*)
                    # k = sqrt(2m*(E-E_n)/ℏ²)
                    k_at_E = np.sqrt(2 * m_star * (E - E_n) * eV) / hbar
                    # DOS(E) = (m*/π*ℏ²) per unit area
                    dos[i] += m_star / (np.pi * hbar**2 * eV)

        # Normalize by area
        A = (quantum_well.well_width * 1e-9) ** 2
        dos = dos / A

        return DOS(energies, dos, quantum_well)


def compare_dos(dos_list: list, labels: Optional[list] = None) -> plt.Figure:
    """
    Compare multiple DOS curves.

    比较多个DOS曲线。

    Args:
        dos_list: List of DOS objects
        labels: List of labels for each DOS

    Returns:
        Figure object
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    if labels is None:
        labels = [f'DOS {i+1}' for i in range(len(dos_list))]

    for dos, label in zip(dos_list, labels):
        ax.plot(dos.energies, dos.dos, linewidth=2, label=label)

    ax.set_xlabel('Energy (eV)', fontsize=12)
    ax.set_ylabel('DOS (states/eV)', fontsize=12)
    ax.set_title('Density of States Comparison', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig
