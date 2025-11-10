"""
Dataset generation and management for machine learning.

机器学习的数据集生成与管理。
"""

import numpy as np
import h5py
from typing import List, Tuple, Optional, Dict
from pathlib import Path
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from ..structures import QuantumWell, get_material
from ..dft import DFTCalculator


class QuantumWellDataset(Dataset):
    """
    PyTorch dataset for quantum well structures.

    量子阱结构的PyTorch数据集。

    Attributes:
        structures: List of quantum well parameters
        targets: Target properties (DOS, band structure, etc.)
        transform: Optional data transformation
    """

    def __init__(
        self,
        structures: List[Dict],
        targets: np.ndarray,
        transform: Optional[callable] = None
    ):
        """
        Initialize dataset.

        初始化数据集。

        Args:
            structures: List of quantum well parameter dictionaries
            targets: Target values (DOS, energies, etc.)
            transform: Optional transformation function
        """
        self.structures = structures
        self.targets = targets
        self.transform = transform

    def __len__(self) -> int:
        return len(self.structures)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single data sample.

        获取单个数据样本。

        Args:
            idx: Index

        Returns:
            Tuple of (input_features, target)
        """
        # Convert structure parameters to feature vector
        structure = self.structures[idx]
        features = self._structure_to_features(structure)

        # Get target
        target = self.targets[idx]

        # Convert to tensors
        x = torch.FloatTensor(features)
        y = torch.FloatTensor(target)

        if self.transform:
            x = self.transform(x)

        return x, y

    def _structure_to_features(self, structure: Dict) -> np.ndarray:
        """
        Convert structure parameters to feature vector.

        将结构参数转换为特征向量。

        Args:
            structure: Structure parameter dictionary

        Returns:
            Feature array
        """
        features = [
            structure['well_width'],
            structure['barrier_width'],
            structure['num_wells'],
            structure['well_band_gap'],
            structure['barrier_band_gap'],
            structure['well_effective_mass'],
            structure['barrier_effective_mass'],
            structure['conduction_band_offset'],
        ]
        return np.array(features, dtype=np.float32)

    @classmethod
    def load_from_hdf5(cls, filename: str) -> 'QuantumWellDataset':
        """
        Load dataset from HDF5 file.

        从HDF5文件加载数据集。

        Args:
            filename: HDF5 file path

        Returns:
            QuantumWellDataset object
        """
        with h5py.File(filename, 'r') as f:
            structures = []
            for i in range(len(f['structures'])):
                structure = {
                    key: f['structures'][str(i)].attrs[key]
                    for key in f['structures'][str(i)].attrs.keys()
                }
                structures.append(structure)

            targets = f['targets'][:]

        return cls(structures, targets)

    def save_to_hdf5(self, filename: str):
        """
        Save dataset to HDF5 file.

        保存数据集到HDF5文件。

        Args:
            filename: Output HDF5 file path
        """
        with h5py.File(filename, 'w') as f:
            # Save structures
            structures_group = f.create_group('structures')
            for i, structure in enumerate(self.structures):
                struct_group = structures_group.create_group(str(i))
                for key, value in structure.items():
                    struct_group.attrs[key] = value

            # Save targets
            f.create_dataset('targets', data=self.targets)


class DataGenerator:
    """
    Generate training data by computing DFT properties for various structures.

    通过计算各种结构的DFT性质来生成训练数据。
    """

    def __init__(self, dft_calculator: Optional[DFTCalculator] = None):
        """
        Initialize data generator.

        初始化数据生成器。

        Args:
            dft_calculator: DFT calculator to use
        """
        self.dft_calculator = dft_calculator or DFTCalculator(method='analytical')

    def generate_dataset(
        self,
        num_samples: int = 1000,
        well_materials: Optional[List[str]] = None,
        barrier_materials: Optional[List[str]] = None,
        well_width_range: Tuple[float, float] = (5.0, 20.0),
        barrier_width_range: Tuple[float, float] = (10.0, 30.0),
        num_wells_range: Tuple[int, int] = (1, 3),
        target_type: str = 'dos',
        energy_points: int = 100,
        save_path: Optional[str] = None
    ) -> QuantumWellDataset:
        """
        Generate a dataset of quantum well structures and their properties.

        生成量子阱结构及其性质的数据集。

        Args:
            num_samples: Number of samples to generate
            well_materials: List of well materials to sample from
            barrier_materials: List of barrier materials to sample from
            well_width_range: (min, max) well width in nm
            barrier_width_range: (min, max) barrier width in nm
            num_wells_range: (min, max) number of wells
            target_type: Type of target ('dos', 'energy_levels', 'transitions')
            energy_points: Number of energy points for DOS
            save_path: Optional path to save dataset

        Returns:
            QuantumWellDataset object
        """
        if well_materials is None:
            well_materials = ['GaAs', 'InAs', 'GaN']

        if barrier_materials is None:
            barrier_materials = ['Al0.3Ga0.7As', 'AlAs', 'Al0.3Ga0.7N']

        structures = []
        targets = []

        print(f"Generating {num_samples} quantum well samples...")

        for _ in tqdm(range(num_samples)):
            # Randomly sample structure parameters
            well_mat_name = np.random.choice(well_materials)
            barrier_mat_name = np.random.choice(barrier_materials)

            # Ensure materials are compatible (same system)
            if 'N' in well_mat_name and 'N' not in barrier_mat_name:
                continue
            if 'N' not in well_mat_name and 'N' in barrier_mat_name:
                continue

            well_width = np.random.uniform(*well_width_range)
            barrier_width = np.random.uniform(*barrier_width_range)
            num_wells = np.random.randint(*num_wells_range)

            # Create quantum well
            try:
                qw = QuantumWell(
                    well_material=well_mat_name,
                    barrier_material=barrier_mat_name,
                    well_width=well_width,
                    barrier_width=barrier_width,
                    num_wells=num_wells
                )
            except Exception as e:
                print(f"Error creating structure: {e}")
                continue

            # Store structure parameters
            structure_dict = {
                'well_material': well_mat_name,
                'barrier_material': barrier_mat_name,
                'well_width': well_width,
                'barrier_width': barrier_width,
                'num_wells': num_wells,
                'well_band_gap': qw.well_material.band_gap,
                'barrier_band_gap': qw.barrier_material.band_gap,
                'well_effective_mass': qw.well_material.effective_mass_e,
                'barrier_effective_mass': qw.barrier_material.effective_mass_e,
                'conduction_band_offset': qw.conduction_band_offset(),
            }

            # Calculate target property
            if target_type == 'dos':
                dos = self.dft_calculator.calculate_dos(
                    qw,
                    energy_range=(0, 2.0),
                    num_points=energy_points
                )
                target = dos.dos
            elif target_type == 'energy_levels':
                target = qw.energy_levels(num_levels=5)
                # Pad with zeros if fewer than 5 levels
                if len(target) < 5:
                    target = np.pad(target, (0, 5 - len(target)), constant_values=0)
            elif target_type == 'transitions':
                target = self.dft_calculator.calculate_transition_energies(qw, num_levels=3)
                # Pad to fixed size
                if len(target) < 9:
                    target = np.pad(target, (0, 9 - len(target)), constant_values=0)
                else:
                    target = target[:9]
            else:
                raise ValueError(f"Unknown target type: {target_type}")

            structures.append(structure_dict)
            targets.append(target)

        # Convert to numpy array
        targets = np.array(targets, dtype=np.float32)

        # Create dataset
        dataset = QuantumWellDataset(structures, targets)

        # Save if requested
        if save_path:
            dataset.save_to_hdf5(save_path)
            print(f"Dataset saved to {save_path}")

        return dataset

    def augment_dataset(
        self,
        dataset: QuantumWellDataset,
        augmentation_factor: int = 2
    ) -> QuantumWellDataset:
        """
        Augment dataset by adding noise to structures.

        通过向结构添加噪声来增强数据集。

        Args:
            dataset: Original dataset
            augmentation_factor: How many augmented copies to create

        Returns:
            Augmented dataset
        """
        augmented_structures = []
        augmented_targets = []

        for structure, target in zip(dataset.structures, dataset.targets):
            # Add original
            augmented_structures.append(structure)
            augmented_targets.append(target)

            # Add augmented copies
            for _ in range(augmentation_factor - 1):
                aug_structure = structure.copy()

                # Add small noise to parameters
                aug_structure['well_width'] *= (1 + np.random.normal(0, 0.05))
                aug_structure['barrier_width'] *= (1 + np.random.normal(0, 0.05))

                # Recalculate target with noisy structure
                # (In practice, you might want to use interpolation instead)
                augmented_structures.append(aug_structure)
                augmented_targets.append(target)  # Use same target for simplicity

        augmented_targets = np.array(augmented_targets)

        return QuantumWellDataset(augmented_structures, augmented_targets)
