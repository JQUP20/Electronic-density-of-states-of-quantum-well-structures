"""
Unit conversion utilities.

单位转换工具。
"""

import numpy as np


# Physical constants (物理常数)
HBAR = 1.054571817e-34  # J·s
M_E = 9.1093837015e-31  # kg (electron mass)
E_CHARGE = 1.602176634e-19  # C (elementary charge)
K_B = 1.380649e-23  # J/K (Boltzmann constant)
K_B_EV = 8.617333262e-5  # eV/K


def convert_energy(value: float, from_unit: str, to_unit: str) -> float:
    """
    Convert energy between different units.

    在不同单位之间转换能量。

    Supported units: eV, J, meV, kcal/mol, cm-1

    Args:
        value: Energy value
        from_unit: Source unit
        to_unit: Target unit

    Returns:
        Converted energy value
    """
    # Convert to eV first
    if from_unit == 'eV':
        value_eV = value
    elif from_unit == 'J':
        value_eV = value / E_CHARGE
    elif from_unit == 'meV':
        value_eV = value / 1000
    elif from_unit == 'kcal/mol':
        value_eV = value * 0.043364  # 1 kcal/mol = 0.043364 eV
    elif from_unit == 'cm-1':
        value_eV = value * 1.23984e-4  # 1 cm^-1 = 1.23984e-4 eV
    else:
        raise ValueError(f"Unknown energy unit: {from_unit}")

    # Convert from eV to target unit
    if to_unit == 'eV':
        return value_eV
    elif to_unit == 'J':
        return value_eV * E_CHARGE
    elif to_unit == 'meV':
        return value_eV * 1000
    elif to_unit == 'kcal/mol':
        return value_eV / 0.043364
    elif to_unit == 'cm-1':
        return value_eV / 1.23984e-4
    else:
        raise ValueError(f"Unknown energy unit: {to_unit}")


def convert_length(value: float, from_unit: str, to_unit: str) -> float:
    """
    Convert length between different units.

    在不同单位之间转换长度。

    Supported units: nm, m, Angstrom, bohr

    Args:
        value: Length value
        from_unit: Source unit
        to_unit: Target unit

    Returns:
        Converted length value
    """
    # Convert to nm first
    if from_unit == 'nm':
        value_nm = value
    elif from_unit == 'm':
        value_nm = value * 1e9
    elif from_unit == 'Angstrom' or from_unit == 'A':
        value_nm = value / 10
    elif from_unit == 'bohr':
        value_nm = value * 0.0529177  # 1 bohr = 0.0529177 nm
    else:
        raise ValueError(f"Unknown length unit: {from_unit}")

    # Convert from nm to target unit
    if to_unit == 'nm':
        return value_nm
    elif to_unit == 'm':
        return value_nm / 1e9
    elif to_unit == 'Angstrom' or to_unit == 'A':
        return value_nm * 10
    elif to_unit == 'bohr':
        return value_nm / 0.0529177
    else:
        raise ValueError(f"Unknown length unit: {to_unit}")


def wavelength_to_energy(wavelength: float, wavelength_unit: str = 'nm') -> float:
    """
    Convert wavelength to photon energy.

    将波长转换为光子能量。

    E (eV) = 1240 / λ (nm)

    Args:
        wavelength: Wavelength value
        wavelength_unit: Wavelength unit ('nm', 'm', 'um')

    Returns:
        Energy in eV
    """
    # Convert to nm
    wavelength_nm = convert_length(wavelength, wavelength_unit, 'nm')

    # E = hc/λ
    energy_eV = 1239.84193 / wavelength_nm  # More precise value

    return energy_eV


def energy_to_wavelength(energy: float, energy_unit: str = 'eV') -> float:
    """
    Convert photon energy to wavelength.

    将光子能量转换为波长。

    λ (nm) = 1240 / E (eV)

    Args:
        energy: Energy value
        energy_unit: Energy unit

    Returns:
        Wavelength in nm
    """
    # Convert to eV
    energy_eV = convert_energy(energy, energy_unit, 'eV')

    # λ = hc/E
    wavelength_nm = 1239.84193 / energy_eV

    return wavelength_nm


def temperature_to_thermal_energy(temperature: float) -> float:
    """
    Convert temperature to thermal energy.

    将温度转换为热能。

    E = k_B * T

    Args:
        temperature: Temperature in Kelvin

    Returns:
        Thermal energy in eV
    """
    return K_B_EV * temperature


def effective_mass_to_si(m_star: float) -> float:
    """
    Convert effective mass from m_e units to kg.

    将有效质量从m_e单位转换为kg。

    Args:
        m_star: Effective mass in units of m_e

    Returns:
        Effective mass in kg
    """
    return m_star * M_E


def energy_to_frequency(energy: float, energy_unit: str = 'eV') -> float:
    """
    Convert energy to frequency.

    将能量转换为频率。

    ν = E / h

    Args:
        energy: Energy value
        energy_unit: Energy unit

    Returns:
        Frequency in Hz
    """
    # Convert to Joules
    energy_J = convert_energy(energy, energy_unit, 'J')

    # ν = E/h
    h = 6.62607015e-34  # J·s
    frequency = energy_J / h

    return frequency


def frequency_to_energy(frequency: float) -> float:
    """
    Convert frequency to energy.

    将频率转换为能量。

    E = h * ν

    Args:
        frequency: Frequency in Hz

    Returns:
        Energy in eV
    """
    h = 6.62607015e-34  # J·s
    energy_J = h * frequency
    return convert_energy(energy_J, 'J', 'eV')
