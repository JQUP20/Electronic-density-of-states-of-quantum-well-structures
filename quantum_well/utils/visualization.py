"""
Visualization utilities for quantum wells.

量子阱的可视化工具。
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional
from ..structures import QuantumWell
from ..dft.dos import DOS


def plot_quantum_well(
    quantum_well: QuantumWell,
    show_levels: bool = True,
    show_wavefunctions: bool = True,
    num_levels: int = 3,
    figsize: tuple = (12, 8)
) -> plt.Figure:
    """
    Create comprehensive quantum well visualization.

    创建综合量子阱可视化。

    Args:
        quantum_well: QuantumWell structure
        show_levels: Show energy levels
        show_wavefunctions: Show wavefunctions
        num_levels: Number of energy levels to show
        figsize: Figure size

    Returns:
        Figure object
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # 1. Potential profile with energy levels
    ax1 = axes[0, 0]
    z, V = quantum_well.get_potential_profile()
    ax1.plot(z, V, 'k-', linewidth=2, label='Potential')

    if show_levels:
        E_levels = quantum_well.energy_levels(num_levels=num_levels)
        for i, E in enumerate(E_levels):
            ax1.axhline(E, color='r', linestyle='--', alpha=0.7,
                       label=f'E_{i+1}={E:.3f} eV' if i < 3 else '')

            if show_wavefunctions and i < num_levels:
                z_psi, psi = quantum_well.get_wavefunction(n=i+1)
                psi_scaled = psi * 0.1 * V.max() + E
                z_psi_centered = z_psi + quantum_well.barrier_width
                ax1.plot(z_psi_centered, psi_scaled, alpha=0.6, linewidth=1.5)

    ax1.set_xlabel('Position (nm)', fontsize=11)
    ax1.set_ylabel('Energy (eV)', fontsize=11)
    ax1.set_title('(a) Potential Profile & Energy Levels', fontsize=12)
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # 2. Density of States
    ax2 = axes[0, 1]
    from ..dft import DOSCalculator
    dos_calc = DOSCalculator(method='analytical')
    dos = dos_calc.calculate(quantum_well, energy_range=(0, 1.5), num_points=500)
    ax2.plot(dos.energies, dos.dos, 'b-', linewidth=2)
    ax2.set_xlabel('Energy (eV)', fontsize=11)
    ax2.set_ylabel('DOS (states/eV)', fontsize=11)
    ax2.set_title('(b) Density of States', fontsize=12)
    ax2.grid(True, alpha=0.3)

    # 3. Material properties
    ax3 = axes[1, 0]
    ax3.axis('off')
    info_text = f"""
    Structure Information:

    Well Material: {quantum_well.well_material.name}
      - Band Gap: {quantum_well.well_material.band_gap:.3f} eV
      - Effective Mass: {quantum_well.well_material.effective_mass_e:.3f} m₀
      - Width: {quantum_well.well_width:.2f} nm

    Barrier Material: {quantum_well.barrier_material.name}
      - Band Gap: {quantum_well.barrier_material.band_gap:.3f} eV
      - Effective Mass: {quantum_well.barrier_material.effective_mass_e:.3f} m₀
      - Width: {quantum_well.barrier_width:.2f} nm

    Band Offsets:
      - Conduction: {quantum_well.conduction_band_offset():.3f} eV
      - Valence: {quantum_well.valence_band_offset():.3f} eV

    Number of Wells: {quantum_well.num_wells}
    Total Width: {quantum_well.total_width:.2f} nm
    """
    ax3.text(0.1, 0.5, info_text, fontsize=10, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    ax3.set_title('(c) Structure Information', fontsize=12)

    # 4. Energy level diagram
    ax4 = axes[1, 1]
    if show_levels:
        E_c = quantum_well.energy_levels(num_levels=5, band_type='conduction')
        E_v = quantum_well.energy_levels(num_levels=3, band_type='valence')
        E_gap = quantum_well.well_material.band_gap

        # Plot conduction band levels
        for i, E in enumerate(E_c):
            ax4.plot([0, 1], [E_gap + E, E_gap + E], 'r-', linewidth=2)
            ax4.text(1.1, E_gap + E, f'E_c{i+1}', fontsize=9)

        # Plot valence band levels
        for i, E in enumerate(E_v):
            ax4.plot([0, 1], [-E, -E], 'b-', linewidth=2)
            ax4.text(1.1, -E, f'E_v{i+1}', fontsize=9)

        # Plot band gap
        ax4.fill_between([0, 1], 0, E_gap, alpha=0.2, color='gray')

    ax4.axhline(0, color='k', linestyle='-', linewidth=1)
    ax4.axhline(E_gap, color='k', linestyle='-', linewidth=1)
    ax4.set_xlim(-0.2, 1.5)
    ax4.set_ylabel('Energy (eV)', fontsize=11)
    ax4.set_title('(d) Energy Level Diagram', fontsize=12)
    ax4.set_xticks([])
    ax4.grid(True, alpha=0.3, axis='y')

    plt.suptitle(f'{quantum_well.well_material.name}/{quantum_well.barrier_material.name} Quantum Well',
                fontsize=14, fontweight='bold')
    plt.tight_layout()

    return fig


def plot_comparison(
    quantum_wells: List[QuantumWell],
    property_type: str = 'dos',
    labels: Optional[List[str]] = None,
    figsize: tuple = (10, 6)
) -> plt.Figure:
    """
    Compare properties of multiple quantum wells.

    比较多个量子阱的性质。

    Args:
        quantum_wells: List of QuantumWell structures
        property_type: Property to compare ('dos', 'levels', 'potential')
        labels: Labels for each structure
        figsize: Figure size

    Returns:
        Figure object
    """
    if labels is None:
        labels = [f'QW {i+1}' for i in range(len(quantum_wells))]

    fig, ax = plt.subplots(figsize=figsize)

    if property_type == 'dos':
        from ..dft import DOSCalculator
        dos_calc = DOSCalculator(method='analytical')

        for qw, label in zip(quantum_wells, labels):
            dos = dos_calc.calculate(qw, energy_range=(0, 1.5), num_points=500)
            ax.plot(dos.energies, dos.dos, linewidth=2, label=label)

        ax.set_xlabel('Energy (eV)', fontsize=12)
        ax.set_ylabel('DOS (states/eV)', fontsize=12)
        ax.set_title('Density of States Comparison', fontsize=14)

    elif property_type == 'levels':
        x_positions = np.arange(len(quantum_wells))
        width = 0.15

        for i, (qw, label) in enumerate(zip(quantum_wells, labels)):
            E_levels = qw.energy_levels(num_levels=5)
            x = x_positions[i]

            for j, E in enumerate(E_levels):
                ax.plot([x - width/2, x + width/2], [E, E],
                       linewidth=3, label=f'{label} E_{j+1}' if j == 0 else '')

        ax.set_xticks(x_positions)
        ax.set_xticklabels(labels)
        ax.set_ylabel('Energy (eV)', fontsize=12)
        ax.set_title('Energy Levels Comparison', fontsize=14)

    elif property_type == 'potential':
        for qw, label in zip(quantum_wells, labels):
            z, V = qw.get_potential_profile()
            ax.plot(z, V, linewidth=2, label=label)

        ax.set_xlabel('Position (nm)', fontsize=12)
        ax.set_ylabel('Potential (eV)', fontsize=12)
        ax.set_title('Potential Profile Comparison', fontsize=14)

    else:
        raise ValueError(f"Unknown property type: {property_type}")

    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    return fig


def plot_dos_vs_dft(
    quantum_well: QuantumWell,
    ml_dos: DOS,
    dft_dos: DOS,
    figsize: tuple = (10, 6)
) -> plt.Figure:
    """
    Compare ML-predicted DOS with DFT calculation.

    比较机器学习预测的DOS与DFT计算。

    Args:
        quantum_well: QuantumWell structure
        ml_dos: ML-predicted DOS
        dft_dos: DFT-calculated DOS
        figsize: Figure size

    Returns:
        Figure object
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Plot DOS comparison
    ax1.plot(dft_dos.energies, dft_dos.dos, 'b-', linewidth=2, label='DFT', alpha=0.7)
    ax1.plot(ml_dos.energies, ml_dos.dos, 'r--', linewidth=2, label='ML Prediction', alpha=0.7)
    ax1.set_xlabel('Energy (eV)', fontsize=12)
    ax1.set_ylabel('DOS (states/eV)', fontsize=12)
    ax1.set_title('DOS Comparison', fontsize=13)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot error
    if len(dft_dos.energies) == len(ml_dos.energies):
        error = np.abs(dft_dos.dos - ml_dos.dos)
        ax2.plot(dft_dos.energies, error, 'g-', linewidth=2)
        ax2.fill_between(dft_dos.energies, 0, error, alpha=0.3, color='g')
        ax2.set_xlabel('Energy (eV)', fontsize=12)
        ax2.set_ylabel('Absolute Error', fontsize=12)
        ax2.set_title('Prediction Error', fontsize=13)
        ax2.grid(True, alpha=0.3)

        # Add RMSE text
        rmse = np.sqrt(np.mean(error**2))
        ax2.text(0.05, 0.95, f'RMSE = {rmse:.4f}',
                transform=ax2.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle(f'{quantum_well.well_material.name}/{quantum_well.barrier_material.name} '
                f'- ML vs DFT', fontsize=14, fontweight='bold')
    plt.tight_layout()

    return fig
