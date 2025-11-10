"""
Absorption spectrum calculations for quantum wells.

量子阱的吸收光谱计算。
"""

import numpy as np
from typing import Optional, Tuple
import matplotlib.pyplot as plt
from ..structures import QuantumWell
from ..dft import DFTCalculator


class AbsorptionSpectrum:
    """
    Represents an optical absorption spectrum.

    表示光学吸收光谱。

    Attributes:
        energies: Photon energies in eV (光子能量)
        wavelengths: Wavelengths in nm (波长)
        absorption: Absorption coefficient (吸收系数)
        quantum_well: Associated quantum well
    """

    def __init__(
        self,
        energies: np.ndarray,
        absorption: np.ndarray,
        quantum_well: Optional[QuantumWell] = None
    ):
        """
        Initialize absorption spectrum.

        初始化吸收光谱。

        Args:
            energies: Photon energies in eV
            absorption: Absorption coefficient (arbitrary units)
            quantum_well: Associated quantum well
        """
        self.energies = energies
        self.absorption = absorption
        self.quantum_well = quantum_well

        # Convert energy to wavelength: λ(nm) = 1240/E(eV)
        self.wavelengths = 1240.0 / energies

    def plot(
        self,
        x_axis: str = 'energy',
        ax: Optional[plt.Axes] = None,
        **kwargs
    ) -> plt.Figure:
        """
        Plot absorption spectrum.

        绘制吸收光谱。

        Args:
            x_axis: 'energy' or 'wavelength'
            ax: Matplotlib axes
            **kwargs: Additional plotting arguments

        Returns:
            Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        else:
            fig = ax.get_figure()

        if x_axis == 'energy':
            ax.plot(self.energies, self.absorption, linewidth=2, **kwargs)
            ax.set_xlabel('Photon Energy (eV)', fontsize=12)
        elif x_axis == 'wavelength':
            ax.plot(self.wavelengths, self.absorption, linewidth=2, **kwargs)
            ax.set_xlabel('Wavelength (nm)', fontsize=12)
        else:
            raise ValueError(f"Unknown x_axis: {x_axis}")

        ax.set_ylabel('Absorption (a.u.)', fontsize=12)

        if self.quantum_well is not None:
            title = f'Absorption: {self.quantum_well.well_material.name}/{self.quantum_well.barrier_material.name}'
            ax.set_title(title, fontsize=14)
        else:
            ax.set_title('Absorption Spectrum', fontsize=14)

        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig

    def save(self, filename: str):
        """
        Save absorption spectrum to file.

        保存吸收光谱到文件。

        Args:
            filename: Output filename
        """
        data = np.column_stack([self.energies, self.wavelengths, self.absorption])
        header = "Energy (eV)\tWavelength (nm)\tAbsorption (a.u.)"

        if filename.endswith('.npy'):
            np.save(filename, data)
        else:
            np.savetxt(filename, data, header=header, delimiter='\t')


class AbsorptionCalculator:
    """
    Calculator for optical absorption in quantum wells.

    量子阱光学吸收计算器。

    Calculates absorption spectrum based on intersubband transitions.

    基于子带间跃迁计算吸收光谱。
    """

    def __init__(self, dft_calculator: Optional[DFTCalculator] = None):
        """
        Initialize absorption calculator.

        初始化吸收计算器。

        Args:
            dft_calculator: DFT calculator for electronic structure
        """
        self.dft_calculator = dft_calculator or DFTCalculator(method='analytical')

    def calculate(
        self,
        quantum_well: QuantumWell,
        energy_range: Optional[Tuple[float, float]] = None,
        num_points: int = 1000,
        broadening: float = 0.02,
        num_levels: int = 5
    ) -> AbsorptionSpectrum:
        """
        Calculate absorption spectrum.

        计算吸收光谱。

        Args:
            quantum_well: QuantumWell structure
            energy_range: (E_min, E_max) in eV for photon energy
            num_points: Number of energy points
            broadening: Line broadening in eV
            num_levels: Number of energy levels to consider

        Returns:
            AbsorptionSpectrum object
        """
        # Get transition energies
        transition_energies = self.dft_calculator.calculate_transition_energies(
            quantum_well, num_levels
        )

        # Set energy range
        if energy_range is None:
            E_min = max(0, transition_energies.min() - 0.5)
            E_max = transition_energies.max() + 0.5
        else:
            E_min, E_max = energy_range

        energies = np.linspace(E_min, E_max, num_points)

        # Calculate absorption using Lorentzian lineshape
        absorption = np.zeros_like(energies)

        for E_trans in transition_energies:
            # Lorentzian: A(E) = (Γ/2π) / ((E - E_trans)² + (Γ/2)²)
            lorentzian = (broadening / (2 * np.pi)) / (
                (energies - E_trans)**2 + (broadening / 2)**2
            )
            absorption += lorentzian

        # Normalize
        if absorption.max() > 0:
            absorption = absorption / absorption.max()

        return AbsorptionSpectrum(energies, absorption, quantum_well)

    def calculate_intersubband_absorption(
        self,
        quantum_well: QuantumWell,
        energy_range: Optional[Tuple[float, float]] = None,
        num_points: int = 1000,
        broadening: float = 0.01
    ) -> AbsorptionSpectrum:
        """
        Calculate intersubband absorption (within conduction band).

        计算子带间吸收（导带内）。

        Args:
            quantum_well: QuantumWell structure
            energy_range: Energy range in eV
            num_points: Number of energy points
            broadening: Line broadening in eV

        Returns:
            AbsorptionSpectrum object
        """
        # Get conduction band energy levels
        E_levels = quantum_well.energy_levels(num_levels=5, band_type='conduction')

        # Calculate transitions between subbands
        transitions = []
        oscillator_strengths = []

        for i, E_i in enumerate(E_levels):
            for j, E_j in enumerate(E_levels):
                if j > i:  # Only upward transitions
                    delta_E = E_j - E_i
                    transitions.append(delta_E)

                    # Oscillator strength (simplified)
                    # For real calculations, need to compute dipole matrix elements
                    f_ij = 1.0 / (j - i)  # Simplified model
                    oscillator_strengths.append(f_ij)

        transitions = np.array(transitions)
        oscillator_strengths = np.array(oscillator_strengths)

        # Set energy range
        if energy_range is None:
            if len(transitions) > 0:
                E_min = max(0, transitions.min() - 0.1)
                E_max = transitions.max() + 0.1
            else:
                E_min, E_max = 0, 1.0
        else:
            E_min, E_max = energy_range

        energies = np.linspace(E_min, E_max, num_points)
        absorption = np.zeros_like(energies)

        # Add Lorentzian peaks
        for E_trans, f in zip(transitions, oscillator_strengths):
            lorentzian = f * (broadening / (2 * np.pi)) / (
                (energies - E_trans)**2 + (broadening / 2)**2
            )
            absorption += lorentzian

        # Normalize
        if absorption.max() > 0:
            absorption = absorption / absorption.max()

        return AbsorptionSpectrum(energies, absorption, quantum_well)

    def calculate_exciton_absorption(
        self,
        quantum_well: QuantumWell,
        energy_range: Optional[Tuple[float, float]] = None,
        num_points: int = 1000,
        broadening: float = 0.02
    ) -> AbsorptionSpectrum:
        """
        Calculate excitonic absorption spectrum.

        计算激子吸收光谱。

        Includes excitonic effects (electron-hole Coulomb interaction).

        包括激子效应（电子-空穴库仑相互作用）。

        Args:
            quantum_well: QuantumWell structure
            energy_range: Energy range in eV
            num_points: Number of energy points
            broadening: Line broadening in eV

        Returns:
            AbsorptionSpectrum object
        """
        # Get transition energies
        transition_energies = self.dft_calculator.calculate_transition_energies(
            quantum_well, num_levels=3
        )

        # Calculate exciton binding energy (2D)
        # E_b = 4 * E_Rydberg for 2D (simplified)
        # E_Rydberg = 13.6 eV * (m_reduced / m_e) / ε_r²
        m_e_star = quantum_well.well_material.effective_mass_e
        m_h_star = quantum_well.well_material.effective_mass_h
        m_reduced = (m_e_star * m_h_star) / (m_e_star + m_h_star)
        eps_r = quantum_well.well_material.dielectric_constant

        E_Rydberg = 13.6 * m_reduced / (eps_r**2)
        E_binding_2D = 4 * E_Rydberg  # 2D exciton binding energy

        # Shift transition energies by binding energy
        exciton_energies = transition_energies - E_binding_2D

        # Set energy range
        if energy_range is None:
            E_min = max(0, exciton_energies.min() - 0.5)
            E_max = exciton_energies.max() + 0.5
        else:
            E_min, E_max = energy_range

        energies = np.linspace(E_min, E_max, num_points)
        absorption = np.zeros_like(energies)

        # Add exciton peaks with enhanced oscillator strength
        for i, E_ex in enumerate(exciton_energies):
            # Exciton peaks are stronger than free carrier transitions
            strength = 5.0 / (i + 1)  # Decreasing strength for higher states

            lorentzian = strength * (broadening / (2 * np.pi)) / (
                (energies - E_ex)**2 + (broadening / 2)**2
            )
            absorption += lorentzian

        # Add continuum absorption above band gap
        E_gap_eff = quantum_well.well_material.band_gap
        continuum_mask = energies > E_gap_eff
        absorption[continuum_mask] += 0.5 * np.sqrt(
            np.maximum(0, energies[continuum_mask] - E_gap_eff)
        )

        # Normalize
        if absorption.max() > 0:
            absorption = absorption / absorption.max()

        return AbsorptionSpectrum(energies, absorption, quantum_well)
