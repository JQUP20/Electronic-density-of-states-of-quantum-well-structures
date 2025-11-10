"""
Deep Learning model for DOS prediction.

用于DOS预测的深度学习模型。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from typing import Optional, Tuple, Dict, List
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

from .dataset import QuantumWellDataset
from ..dft.dos import DOS
from ..structures import QuantumWell


class DOSNet(nn.Module):
    """
    Neural network for DOS prediction.

    DOS预测神经网络。

    Architecture: Fully connected feed-forward network with residual connections.

    架构：具有残差连接的全连接前馈网络。
    """

    def __init__(
        self,
        input_dim: int = 8,
        output_dim: int = 100,
        hidden_dims: List[int] = [128, 256, 512, 256, 128]
    ):
        """
        Initialize DOS prediction network.

        初始化DOS预测网络。

        Args:
            input_dim: Input feature dimension
            output_dim: Output DOS dimension (number of energy points)
            hidden_dims: List of hidden layer dimensions
        """
        super(DOSNet, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        # Build layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.ReLU())  # DOS is non-negative

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        前向传播。

        Args:
            x: Input tensor [batch_size, input_dim]

        Returns:
            DOS prediction [batch_size, output_dim]
        """
        return self.network(x)


class DOSPredictor:
    """
    DOS predictor using deep learning.

    使用深度学习的DOS预测器。
    """

    def __init__(
        self,
        input_dim: int = 8,
        output_dim: int = 100,
        hidden_dims: Optional[List[int]] = None,
        device: Optional[str] = None
    ):
        """
        Initialize DOS predictor.

        初始化DOS预测器。

        Args:
            input_dim: Input feature dimension
            output_dim: Output DOS dimension
            hidden_dims: Hidden layer dimensions
            device: Device to use ('cuda' or 'cpu')
        """
        if hidden_dims is None:
            hidden_dims = [128, 256, 512, 256, 128]

        self.input_dim = input_dim
        self.output_dim = output_dim

        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Initialize model
        self.model = DOSNet(input_dim, output_dim, hidden_dims).to(self.device)

        # Training history
        self.train_losses = []
        self.val_losses = []

        # Energy grid (will be set during training)
        self.energy_min = 0.0
        self.energy_max = 2.0

    def load_data(
        self,
        dataset_path: str,
        batch_size: int = 32,
        val_split: float = 0.2
    ) -> Tuple[DataLoader, DataLoader]:
        """
        Load and prepare data for training.

        加载并准备训练数据。

        Args:
            dataset_path: Path to HDF5 dataset
            batch_size: Batch size
            val_split: Validation split ratio

        Returns:
            Tuple of (train_loader, val_loader)
        """
        # Load dataset
        dataset = QuantumWellDataset.load_from_hdf5(dataset_path)

        # Split into train and validation
        n_val = int(len(dataset) * val_split)
        n_train = len(dataset) - n_val
        train_dataset, val_dataset = random_split(dataset, [n_train, n_val])

        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        return train_loader, val_loader

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 100,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5
    ):
        """
        Train the DOS prediction model.

        训练DOS预测模型。

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of training epochs
            learning_rate: Learning rate
            weight_decay: Weight decay for regularization
        """
        # Loss function and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )

        print(f"Training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0

            for batch_idx, (inputs, targets) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")):
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                # Forward pass
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)

                # Backward pass
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            train_loss /= len(train_loader)
            self.train_losses.append(train_loss)

            # Validation phase
            if val_loader is not None:
                self.model.eval()
                val_loss = 0.0

                with torch.no_grad():
                    for inputs, targets in val_loader:
                        inputs = inputs.to(self.device)
                        targets = targets.to(self.device)

                        outputs = self.model(inputs)
                        loss = criterion(outputs, targets)
                        val_loss += loss.item()

                val_loss /= len(val_loader)
                self.val_losses.append(val_loss)

                # Learning rate scheduling
                scheduler.step(val_loss)

                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            else:
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}")

    def predict(
        self,
        quantum_well: QuantumWell,
        energy_range: Optional[Tuple[float, float]] = None
    ) -> DOS:
        """
        Predict DOS for a quantum well structure.

        预测量子阱结构的DOS。

        Args:
            quantum_well: QuantumWell structure
            energy_range: Energy range in eV

        Returns:
            DOS object
        """
        self.model.eval()

        # Prepare input features
        features = self._quantum_well_to_features(quantum_well)
        x = torch.FloatTensor(features).unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
            dos_values = self.model(x).cpu().numpy()[0]

        # Create energy grid
        if energy_range is None:
            energy_range = (self.energy_min, self.energy_max)

        energies = np.linspace(energy_range[0], energy_range[1], len(dos_values))

        return DOS(energies, dos_values, quantum_well)

    def _quantum_well_to_features(self, quantum_well: QuantumWell) -> np.ndarray:
        """
        Convert quantum well to feature vector.

        将量子阱转换为特征向量。

        Args:
            quantum_well: QuantumWell structure

        Returns:
            Feature array
        """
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
        """
        Save model to file.

        保存模型到文件。

        Args:
            path: Output file path
        """
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'input_dim': self.input_dim,
            'output_dim': self.output_dim,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'energy_min': self.energy_min,
            'energy_max': self.energy_max,
        }
        torch.save(checkpoint, path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """
        Load model from file.

        从文件加载模型。

        Args:
            path: Model file path
        """
        checkpoint = torch.load(path, map_location=self.device)

        # Recreate model with saved dimensions
        self.input_dim = checkpoint['input_dim']
        self.output_dim = checkpoint['output_dim']
        self.model = DOSNet(self.input_dim, self.output_dim).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])

        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.energy_min = checkpoint.get('energy_min', 0.0)
        self.energy_max = checkpoint.get('energy_max', 2.0)

        print(f"Model loaded from {path}")

    def plot_training_history(self) -> plt.Figure:
        """
        Plot training history.

        绘制训练历史。

        Returns:
            Figure object
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(self.train_losses, label='Training Loss', linewidth=2)
        if self.val_losses:
            ax.plot(self.val_losses, label='Validation Loss', linewidth=2)

        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss (MSE)', fontsize=12)
        ax.set_title('Training History', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

        plt.tight_layout()
        return fig

    def evaluate(
        self,
        test_loader: DataLoader
    ) -> Dict[str, float]:
        """
        Evaluate model on test data.

        在测试数据上评估模型。

        Args:
            test_loader: Test data loader

        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        criterion = nn.MSELoss()

        total_loss = 0.0
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for inputs, targets in tqdm(test_loader, desc="Evaluating"):
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                outputs = self.model(inputs)
                loss = criterion(outputs, targets)
                total_loss += loss.item()

                all_predictions.append(outputs.cpu().numpy())
                all_targets.append(targets.cpu().numpy())

        # Calculate metrics
        all_predictions = np.concatenate(all_predictions)
        all_targets = np.concatenate(all_targets)

        mse = total_loss / len(test_loader)
        mae = np.mean(np.abs(all_predictions - all_targets))
        r2 = 1 - np.sum((all_predictions - all_targets)**2) / np.sum((all_targets - np.mean(all_targets))**2)

        metrics = {
            'mse': mse,
            'mae': mae,
            'r2': r2,
        }

        print("Evaluation Metrics:")
        for key, value in metrics.items():
            print(f"  {key.upper()}: {value:.6f}")

        return metrics
