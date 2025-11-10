"""
Comprehensive optical properties calculator for quantum wells.

量子阱的综合光学性质计算器。
"""

import numpy as np
from typing import Optional, Dict, Tuple
import matplotlib.pyplot as plt
from ..structures import QuantumWell
from .absorption import AbsorptionCalculator, AbsorptionSpectrum


class OpticalResponseCalculator:
    """
    Comprehensive optical response calculator.

    综合光学响应计算器。

    Calculates various optical properties including:
    - Absorption spectrum
    - Refractive index
    - Reflectance
    - Photoluminescence (simplified)

    计算各种光学性质，包括：
    - 吸收光谱
    - 折射率
    - 反射率
    - 光致发光（简化）
    """

    def __init__(self):
        """Initialize optical response calculator."""
        self.absorption_calc = AbsorptionCalculator()

    def calculate_absorption(
        self,
        quantum_well: QuantumWell,
        include_excitons: bool = True,
        **kwargs
    ) -> AbsorptionSpectrum:
        """
        Calculate absorption spectrum.

        计算吸收光谱。

        Args:
            quantum_well: QuantumWell structure
            include_excitons: Whether to include excitonic effects
            **kwargs: Additional arguments for absorption calculation

        Returns:
            AbsorptionSpectrum object
        """
        if include_excitons:
            return self.absorption_calc.calculate_exciton_absorption(
                quantum_well, **kwargs
            )
        else:
            return self.absorption_calc.calculate(quantum_well, **kwargs)

    def calculate_refractive_index(
        self,
        quantum_well: QuantumWell,
        energies: np.ndarray
    ) -> np.ndarray:
        """
        Calculate refractive index using Kramers-Kronig relations.

        使用Kramers-Kronig关系计算折射率。

        Args:
            quantum_well: QuantumWell structure
            energies: Photon energies in eV

        Returns:
            Complex refractive index (n + ik)
        """
        # Get absorption spectrum
        absorption = self.absorption_calc.calculate(
            quantum_well,
            energy_range=(energies.min(), energies.max()),
            num_points=len(energies)
        )

        # Imaginary part of refractive index from absorption
        # k = α * λ / (4π) where α is absorption coefficient
        wavelengths = 1240.0 / energies  # nm
        k = absorption.absorption * wavelengths / (4 * np.pi)

        # Real part from Kramers-Kronig relation (simplified)
        # For full calculation, need to perform Hilbert transform
        n_base = quantum_well.well_material.refractive_index
        n = n_base * np.ones_like(energies)

        # Simple dispersion model
        E_gap = quantum_well.well_material.band_gap
        n = n + 0.1 * (energies / E_gap - 1)

        return n + 1j * k

    def calculate_reflectance(
        self,
        quantum_well: QuantumWell,
        energies: np.ndarray,
        incident_angle: float = 0.0
    ) -> np.ndarray:
        """
        Calculate reflectance using Fresnel equations.

        使用Fresnel方程计算反射率。

        Args:
            quantum_well: QuantumWell structure
            energies: Photon energies in eV
            incident_angle: Incident angle in degrees

        Returns:
            Reflectance (0 to 1)
        """
        # Get refractive index
        n_complex = self.calculate_refractive_index(quantum_well, energies)
        n = n_complex.real
        k = n_complex.imag

        # Refractive index of incident medium (air)
        n1 = 1.0

        # Convert angle to radians
        theta_i = np.radians(incident_angle)

        # Fresnel equations for normal incidence (simplified)
        if incident_angle == 0:
            # Normal incidence
            r = ((n - n1) + 1j * k) / ((n + n1) + 1j * k)
            R = np.abs(r)**2
        else:
            # For angled incidence, use full Fresnel equations
            # Snell's law: n1*sin(θ1) = n2*sin(θ2)
            theta_t = np.arcsin(n1 * np.sin(theta_i) / n)

            # s-polarization
            r_s = (n1 * np.cos(theta_i) - n * np.cos(theta_t)) / \
                  (n1 * np.cos(theta_i) + n * np.cos(theta_t))

            # p-polarization
            r_p = (n * np.cos(theta_i) - n1 * np.cos(theta_t)) / \
                  (n * np.cos(theta_i) + n1 * np.cos(theta_t))

            # Average for unpolarized light
            R = 0.5 * (np.abs(r_s)**2 + np.abs(r_p)**2)

        return R

    def calculate_photoluminescence(
        self,
        quantum_well: QuantumWell,
        temperature: float = 300.0,
        energy_range: Optional[Tuple[float, float]] = None,
        num_points: int = 1000
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate photoluminescence spectrum (simplified model).

        计算光致发光光谱（简化模型）。

        Args:
            quantum_well: QuantumWell structure
            temperature: Temperature in Kelvin
            energy_range: Energy range in eV
            num_points: Number of energy points

        Returns:
            Tuple of (energies in eV, PL intensity)
        """
        # Get transition energies
        from ..dft import DFTCalculator
        calc = DFTCalculator(method='analytical')
        transition_energies = calc.calculate_transition_energies(quantum_well, num_levels=3)

        # Set energy range
        if energy_range is None:
            E_min = transition_energies.min() - 0.3
            E_max = transition_energies.max() + 0.3
        else:
            E_min, E_max = energy_range

        energies = np.linspace(E_min, E_max, num_points)

        # Boltzmann constant in eV/K
        k_B = 8.617333262e-5

        # Calculate PL spectrum
        # PL ∝ absorption × Fermi occupation × photon density of states
        pl_intensity = np.zeros_like(energies)

        for E_trans in transition_energies:
            # Gaussian lineshape (thermal broadening)
            sigma = 3 * k_B * temperature  # Thermal broadening
            gaussian = np.exp(-((energies - E_trans)**2) / (2 * sigma**2))

            # Fermi occupation (high energy tail)
            fermi = 1.0 / (1.0 + np.exp((energies - E_trans) / (k_B * temperature)))

            pl_intensity += gaussian * fermi

        # Normalize
        if pl_intensity.max() > 0:
            pl_intensity = pl_intensity / pl_intensity.max()

        return energies, pl_intensity

    def plot_optical_properties(
        self,
        quantum_well: QuantumWell,
        energy_range: Optional[Tuple[float, float]] = None
    ) -> plt.Figure:
        """
        Plot comprehensive optical properties.

        绘制综合光学性质。

        Args:
            quantum_well: QuantumWell structure
            energy_range: Energy range in eV

        Returns:
            Figure with multiple subplots
        """
        # Set energy range
        if energy_range is None:
            E_gap = quantum_well.well_material.band_gap
            E_min = E_gap - 0.5
            E_max = E_gap + 1.5
        else:
            E_min, E_max = energy_range

        energies = np.linspace(E_min, E_max, 1000)

        # Calculate properties
        absorption = self.calculate_absorption(quantum_well, energy_range=(E_min, E_max))
        n_complex = self.calculate_refractive_index(quantum_well, energies)
        reflectance = self.calculate_reflectance(quantum_well, energies)
        pl_energies, pl_intensity = self.calculate_photoluminescence(
            quantum_well, energy_range=(E_min, E_max)
        )

        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Absorption
        ax1 = axes[0, 0]
        ax1.plot(absorption.energies, absorption.absorption, 'b-', linewidth=2)
        ax1.set_xlabel('Energy (eV)', fontsize=11)
        ax1.set_ylabel('Absorption (a.u.)', fontsize=11)
        ax1.set_title('(a) Absorption Spectrum', fontsize=12)
        ax1.grid(True, alpha=0.3)

        # Refractive index
        ax2 = axes[0, 1]
        ax2.plot(energies, n_complex.real, 'r-', linewidth=2, label='n (real)')
        ax2.plot(energies, n_complex.imag, 'b--', linewidth=2, label='k (imaginary)')
        ax2.set_xlabel('Energy (eV)', fontsize=11)
        ax2.set_ylabel('Refractive Index', fontsize=11)
        ax2.set_title('(b) Refractive Index', fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Reflectance
        ax3 = axes[1, 0]
        ax3.plot(energies, reflectance, 'g-', linewidth=2)
        ax3.set_xlabel('Energy (eV)', fontsize=11)
        ax3.set_ylabel('Reflectance', fontsize=11)
        ax3.set_title('(c) Reflectance', fontsize=12)
        ax3.grid(True, alpha=0.3)

        # Photoluminescence
        ax4 = axes[1, 1]
        ax4.plot(pl_energies, pl_intensity, 'm-', linewidth=2)
        ax4.set_xlabel('Energy (eV)', fontsize=11)
        ax4.set_ylabel('PL Intensity (a.u.)', fontsize=11)
        ax4.set_title('(d) Photoluminescence', fontsize=12)
        ax4.grid(True, alpha=0.3)

        # Overall title
        fig.suptitle(
            f'Optical Properties: {quantum_well.well_material.name}/'
            f'{quantum_well.barrier_material.name} Quantum Well',
            fontsize=14,
            fontweight='bold'
        )

        plt.tight_layout()
        return fig

    def generate_report(
        self,
        quantum_well: QuantumWell,
        filename: Optional[str] = None
    ) -> Dict:
        """
        Generate comprehensive optical properties report.

        生成综合光学性质报告。

        Args:
            quantum_well: QuantumWell structure
            filename: Optional filename to save report

        Returns:
            Dictionary with all calculated properties
        """
        report = {
            'structure': quantum_well.to_dict(),
            'band_gap': quantum_well.well_material.band_gap,
            'conduction_band_offset': quantum_well.conduction_band_offset(),
            'valence_band_offset': quantum_well.valence_band_offset(),
        }

        # Calculate energy levels
        E_c = quantum_well.energy_levels(num_levels=5, band_type='conduction')
        E_v = quantum_well.energy_levels(num_levels=5, band_type='valence')
        report['conduction_levels'] = E_c.tolist()
        report['valence_levels'] = E_v.tolist()

        # Calculate transition energies
        from ..dft import DFTCalculator
        calc = DFTCalculator(method='analytical')
        transitions = calc.calculate_transition_energies(quantum_well)
        report['transition_energies'] = transitions.tolist()

        # Save to file if requested
        if filename:
            import json
            with open(filename, 'w') as f:
                json.dump(report, f, indent=2)

        return report
