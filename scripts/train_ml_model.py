"""
Train machine learning model for DOS prediction.

训练用于DOS预测的机器学习模型。
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from quantum_well.ml import DataGenerator, DOSPredictor
from quantum_well.dft import DFTCalculator


def main():
    """Main training script."""
    parser = argparse.ArgumentParser(
        description='Train ML model for DOS prediction (训练DOS预测的ML模型)'
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        default=1000,
        help='Number of training samples to generate (生成的训练样本数量)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs (训练轮数)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size (批量大小)'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=1e-3,
        help='Learning rate (学习率)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='models',
        help='Output directory for trained model (训练模型的输出目录)'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default=None,
        help='Path to existing dataset HDF5 file (现有数据集HDF5文件路径)'
    )
    parser.add_argument(
        '--generate-data',
        action='store_true',
        help='Generate new training data (生成新的训练数据)'
    )

    args = parser.parse_args()

    print("=" * 70)
    print("Quantum Well DOS Predictor - Training Script")
    print("量子阱DOS预测器 - 训练脚本")
    print("=" * 70)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # Generate or load dataset
    if args.generate_data or args.dataset is None:
        print(f"\nGenerating {args.num_samples} training samples...")
        print(f"生成{args.num_samples}个训练样本...")

        data_generator = DataGenerator(
            dft_calculator=DFTCalculator(method='analytical')
        )

        dataset_path = output_dir / 'training_dataset.h5'
        dataset = data_generator.generate_dataset(
            num_samples=args.num_samples,
            well_materials=['GaAs', 'InAs', 'GaN'],
            barrier_materials=['Al0.3Ga0.7As', 'AlAs', 'Al0.3Ga0.7N'],
            well_width_range=(5.0, 20.0),
            barrier_width_range=(10.0, 30.0),
            target_type='dos',
            energy_points=100,
            save_path=str(dataset_path)
        )
        print(f"Dataset saved to {dataset_path}")
    else:
        print(f"\nLoading dataset from {args.dataset}...")
        print(f"从{args.dataset}加载数据集...")
        dataset_path = args.dataset

    # Initialize predictor
    print("\nInitializing DOS predictor...")
    print("初始化DOS预测器...")
    predictor = DOSPredictor(
        input_dim=8,
        output_dim=100,
        hidden_dims=[128, 256, 512, 256, 128]
    )

    # Load data
    print("\nPreparing data loaders...")
    print("准备数据加载器...")
    train_loader, val_loader = predictor.load_data(
        str(dataset_path),
        batch_size=args.batch_size,
        val_split=0.2
    )
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    # Train model
    print("\nStarting training...")
    print("开始训练...")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print("-" * 70)

    predictor.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate
    )

    # Save model
    model_path = output_dir / 'dos_predictor.pth'
    predictor.save(str(model_path))
    print(f"\nModel saved to {model_path}")

    # Plot training history
    print("\nGenerating training history plot...")
    fig = predictor.plot_training_history()
    history_path = output_dir / 'training_history.png'
    fig.savefig(history_path, dpi=150, bbox_inches='tight')
    print(f"Training history saved to {history_path}")

    # Evaluate on validation set
    print("\nEvaluating model...")
    print("评估模型...")
    metrics = predictor.evaluate(val_loader)

    print("\n" + "=" * 70)
    print("Training completed successfully!")
    print("训练成功完成！")
    print("=" * 70)
    print(f"\nModel saved to: {model_path}")
    print(f"Training history: {history_path}")
    print(f"\nFinal Metrics:")
    print(f"  MSE: {metrics['mse']:.6f}")
    print(f"  MAE: {metrics['mae']:.6f}")
    print(f"  R²:  {metrics['r2']:.6f}")


if __name__ == '__main__':
    main()
