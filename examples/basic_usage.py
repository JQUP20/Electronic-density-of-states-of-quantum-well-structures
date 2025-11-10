"""
Basic usage example for quantum well calculations.

量子阱计算的基本使用示例。
"""

import numpy as np
import matplotlib.pyplot as plt
from quantum_well.structures import QuantumWell
from quantum_well.dft import DFTCalculator
from quantum_well.optical import OpticalResponseCalculator
from quantum_well.utils import plot_quantum_well


def main():
    """
    Demonstrate basic quantum well calculations.

    演示基本的量子阱计算。
    """
    print("=" * 60)
    print("Quantum Well Electronic Structure Calculation")
    print("量子阱电子结构计算")
    print("=" * 60)

    # 1. Create a GaAs/AlGaAs quantum well
    print("\n1. Creating GaAs/AlGaAs quantum well...")
    qw = QuantumWell(
        well_material='GaAs',
        barrier_material='Al0.3Ga0.7As',
        well_width=10.0,  # nm
        barrier_width=20.0,  # nm
        num_wells=1
    )
    print(f"   {qw}")
    print(f"   Total width: {qw.total_width:.2f} nm")
    print(f"   Conduction band offset: {qw.conduction_band_offset():.3f} eV")

    # 2. Calculate energy levels
    print("\n2. Calculating energy levels...")
    E_c = qw.energy_levels(num_levels=5, band_type='conduction')
    E_v = qw.energy_levels(num_levels=3, band_type='valence')

    print("   Conduction band levels (eV):")
    for i, E in enumerate(E_c):
        print(f"     E_c{i+1} = {E:.4f} eV")

    print("   Valence band levels (eV):")
    for i, E in enumerate(E_v):
        print(f"     E_v{i+1} = {E:.4f} eV")

    # 3. Calculate DOS
    print("\n3. Calculating density of states...")
    calc = DFTCalculator(method='analytical')
    dos = calc.calculate_dos(qw, energy_range=(0, 1.0), num_points=500)
    print(f"   DOS calculated with {len(dos.energies)} energy points")
    print(f"   Total states (0-0.5 eV): {dos.integrate(0, 0.5):.2f}")

    # 4. Calculate optical properties
    print("\n4. Calculating optical properties...")
    optical_calc = OpticalResponseCalculator()
    absorption = optical_calc.calculate_absorption(
        qw,
        energy_range=(1.0, 2.5),
        include_excitons=True
    )
    print(f"   Absorption spectrum calculated")
    print(f"   Peak wavelength: {absorption.wavelengths[np.argmax(absorption.absorption)]:.2f} nm")

    # 5. Calculate transition energies
    print("\n5. Calculating transition energies...")
    transitions = calc.calculate_transition_energies(qw, num_levels=3)
    print("   Optical transitions (eV):")
    for i, E_trans in enumerate(transitions[:5]):
        print(f"     Transition {i+1}: {E_trans:.4f} eV ({1240/E_trans:.2f} nm)")

    # 6. Visualize results
    print("\n6. Generating visualizations...")

    # Plot comprehensive quantum well visualization
    fig1 = plot_quantum_well(qw, show_levels=True, show_wavefunctions=True)
    fig1.savefig('quantum_well_overview.png', dpi=150, bbox_inches='tight')
    print("   Saved: quantum_well_overview.png")

    # Plot DOS
    fig2 = dos.plot()
    fig2.savefig('dos.png', dpi=150, bbox_inches='tight')
    print("   Saved: dos.png")

    # Plot optical properties
    fig3 = optical_calc.plot_optical_properties(qw, energy_range=(1.0, 2.5))
    fig3.savefig('optical_properties.png', dpi=150, bbox_inches='tight')
    print("   Saved: optical_properties.png")

    # 7. Generate report
    print("\n7. Generating JSON report...")
    report = optical_calc.generate_report(qw, filename='quantum_well_report.json')
    print("   Saved: quantum_well_report.json")

    print("\n" + "=" * 60)
    print("Calculation completed successfully!")
    print("计算成功完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
