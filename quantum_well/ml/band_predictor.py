"""
Deep Learning model for band structure prediction.

用于能带结构预测的深度学习模型。
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, List
import matplotlib.pyplot as plt

from .dos_predictor import DOSNet
from ..structures import QuantumWell


class BandStructureNet(nn.Module):
    """
    Neural network for band structure prediction.

    能带结构预测神经网络。
    """

    def __init__(
        self,
        input_dim: int = 8,
        num_subbands: int = 5,
        hidden_dims: List[int] = [128, 256, 256, 128]
    ):
        """
        Initialize band structure prediction network.

        初始化能带结构预测网络。

        Args:
            input_dim: Input feature dimension
            num_subbands: Number of subbands to predict
            hidden_dims: Hidden layer dimensions
        """
        super(BandStructureNet, self).__init__()

        self.input_dim = input_dim
        self.num_subbands = num_subbands

        # Build layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev_dim = hidden_dim

        # Output layer for energy levels
        layers.append(nn.Linear(prev_dim, num_subbands))
        layers.append(nn.Softplus())  # Ensure positive energies

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.network(x)


class BandStructurePredictor:
    """
    Band structure predictor using deep learning.

    使用深度学习的能带结构预测器。
    """

    def __init__(
        self,
        input_dim: int = 8,
        num_subbands: int = 5,
        hidden_dims: Optional[List[int]] = None,
        device: Optional[str] = None
    ):
        """
        Initialize band structure predictor.

        初始化能带结构预测器。

        Args:
            input_dim: Input feature dimension
            num_subbands: Number of subbands to predict
            hidden_dims: Hidden layer dimensions
            device: Device to use
        """
        if hidden_dims is None:
            hidden_dims = [128, 256, 256, 128]

        self.input_dim = input_dim
        self.num_subbands = num_subbands

        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Initialize model
        self.model = BandStructureNet(input_dim, num_subbands, hidden_dims).to(self.device)

        # Training history
        self.train_losses = []
        self.val_losses = []

    def predict_energy_levels(
        self,
        quantum_well: QuantumWell,
        band_type: str = 'conduction'
    ) -> np.ndarray:
        """
        Predict energy levels for a quantum well.

        预测量子阱的能级。

        Args:
            quantum_well: QuantumWell structure
            band_type: 'conduction' or 'valence'

        Returns:
            Array of predicted energy levels in eV
        """
        self.model.eval()

        # Prepare input features
        features = self._quantum_well_to_features(quantum_well)
        x = torch.FloatTensor(features).unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
            energy_levels = self.model(x).cpu().numpy()[0]

        # Sort energy levels
        energy_levels = np.sort(energy_levels)

        return energy_levels

    def predict_transition_energies(
        self,
        quantum_well: QuantumWell
    ) -> np.ndarray:
        """
        Predict transition energies.

        预测跃迁能量。

        Args:
            quantum_well: QuantumWell structure

        Returns:
            Array of transition energies in eV
        """
        # Get conduction and valence band levels
        E_c = self.predict_energy_levels(quantum_well, 'conduction')
        E_v = self.predict_energy_levels(quantum_well, 'valence')

        # Calculate transitions
        E_gap = quantum_well.well_material.band_gap
        transitions = []

        for E_c_i in E_c:
            for E_v_j in E_v:
                E_trans = E_gap + E_c_i + E_v_j
                transitions.append(E_trans)

        return np.array(sorted(transitions))

    def _quantum_well_to_features(self, quantum_well: QuantumWell) -> np.ndarray:
        """Convert quantum well to feature vector."""
        features = [
            quantum_well.well_width,
            quantum_well.barrier_width,
            quantum_well.num_wells,
            quantum_well.well_material.band_gap,
            quantum_well.barrier_material.band_gap,
            quantum_well.well_material.effective_mass_e,
            quantum_well.barrier_material.effective_mass_e,
            quantum_well.conduction_band_offset(),
        ]
        return np.array(features, dtype=np.float32)

    def save(self, path: str):
        """Save model to file."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'input_dim': self.input_dim,
            'num_subbands': self.num_subbands,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }
        torch.save(checkpoint, path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """Load model from file."""
        checkpoint = torch.load(path, map_location=self.device)

        self.input_dim = checkpoint['input_dim']
        self.num_subbands = checkpoint['num_subbands']
        self.model = BandStructureNet(self.input_dim, self.num_subbands).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])

        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])

        print(f"Model loaded from {path}")
