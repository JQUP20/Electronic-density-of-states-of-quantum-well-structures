# Electronic Density of States of Quantum Well Structures
# 量子阱结构的电子态密度

[English](#english) | [中文](#中文)

---

## English

### Overview

This project combines **Deep Learning** models with **Density Functional Theory (DFT)** calculations to study the electronic structure and optical response of quantum well structures. The goal is to accelerate quantum well design and analysis by using machine learning to predict electronic properties that would traditionally require computationally expensive DFT calculations.

### Features

- **Quantum Well Structure Modeling**: Define and manipulate various quantum well configurations (single, multiple, coupled wells)
- **DFT Integration**: Interface with popular DFT codes (ASE, GPAW) for first-principles calculations
- **Electronic Density of States (DOS)**: Calculate and analyze electronic DOS for quantum wells
- **Optical Response**: Compute absorption spectra, refractive index, and other optical properties
- **Deep Learning Models**: Train neural networks to predict electronic properties from structural parameters
- **Data Pipeline**: Automated workflows for data generation, training, and prediction
- **Visualization**: Rich plotting capabilities for DOS, band structures, and optical spectra

### Project Structure

```
.
├── quantum_well/           # Main source code
│   ├── structures/         # Quantum well structure definitions
│   ├── dft/               # DFT calculation interfaces
│   ├── ml/                # Machine learning models
│   ├── optical/           # Optical response calculations
│   └── utils/             # Utility functions
├── data/                  # Data storage
│   ├── raw/              # Raw DFT calculation outputs
│   └── processed/        # Processed datasets for ML
├── models/               # Saved ML models
├── notebooks/            # Jupyter notebooks for analysis
├── scripts/              # Command-line scripts
├── examples/             # Example usage
├── tests/                # Unit tests
└── docs/                 # Documentation

```

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd Electronic-density-of-states-of-quantum-well-structures

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

### Quick Start

#### 1. Define a Quantum Well Structure

```python
from quantum_well.structures import QuantumWell

# Create a GaAs/AlGaAs quantum well
qw = QuantumWell(
    well_material='GaAs',
    barrier_material='AlGaAs',
    well_width=10.0,  # nm
    barrier_width=20.0,  # nm
    num_wells=1
)
```

#### 2. Calculate DOS using DFT

```python
from quantum_well.dft import DFTCalculator

calc = DFTCalculator(method='gpaw')
dos = calc.calculate_dos(qw)
dos.plot()
```

#### 3. Train a Machine Learning Model

```python
from quantum_well.ml import DOSPredictor

# Load training data
predictor = DOSPredictor()
predictor.load_data('data/processed/training_set.h5')

# Train the model
predictor.train(epochs=100, batch_size=32)
predictor.save('models/dos_predictor.pth')
```

#### 4. Predict DOS for New Structures

```python
# Fast prediction without DFT
predicted_dos = predictor.predict(qw)
predicted_dos.plot()
```

### Scientific Background

#### Quantum Wells

Quantum wells are thin layers of semiconductor material sandwiched between layers of a different semiconductor with a larger band gap. The confinement of electrons in the narrow well region leads to quantization of energy levels, resulting in discrete electronic states.

#### Electronic Density of States

The density of states (DOS) describes the number of electronic states per unit energy interval. For quantum wells, the DOS exhibits characteristic step-like features due to the two-dimensional nature of the confined electrons.

#### DFT Calculations

Density Functional Theory is a quantum mechanical method used to calculate the electronic structure of materials. While accurate, DFT calculations for quantum wells can be computationally expensive, especially when exploring large parameter spaces.

#### Machine Learning Acceleration

By training neural networks on a dataset of DFT-calculated structures, we can create fast surrogate models that predict electronic properties orders of magnitude faster than DFT, enabling rapid screening and optimization of quantum well designs.

### Requirements

- Python >= 3.8
- NumPy, SciPy, Matplotlib
- PyTorch or TensorFlow
- ASE (Atomic Simulation Environment)
- GPAW or other DFT code (optional)
- scikit-learn
- h5py

### Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

### License

MIT License

### Citation

If you use this code in your research, please cite:

```bibtex
@software{quantum_well_ml,
  title={Electronic Density of States of Quantum Well Structures: Deep Learning and DFT},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/quantum-well-dos}
}
```

---

## 中文

### 概述

本项目结合**深度学习**模型与**密度泛函理论（DFT）**计算，研究量子阱结构的电子结构和光学响应。目标是通过使用机器学习预测传统上需要计算密集型DFT计算的电子性质，从而加速量子阱的设计和分析。

### 功能特性

- **量子阱结构建模**：定义和操作各种量子阱配置（单阱、多阱、耦合阱）
- **DFT集成**：与流行的DFT代码（ASE、GPAW）接口，进行第一性原理计算
- **电子态密度（DOS）**：计算和分析量子阱的电子态密度
- **光学响应**：计算吸收光谱、折射率和其他光学性质
- **深度学习模型**：训练神经网络从结构参数预测电子性质
- **数据管道**：自动化的数据生成、训练和预测工作流
- **可视化**：丰富的DOS、能带结构和光学谱图绘制功能

### 项目结构

```
.
├── quantum_well/           # 主要源代码
│   ├── structures/         # 量子阱结构定义
│   ├── dft/               # DFT计算接口
│   ├── ml/                # 机器学习模型
│   ├── optical/           # 光学响应计算
│   └── utils/             # 工具函数
├── data/                  # 数据存储
│   ├── raw/              # 原始DFT计算输出
│   └── processed/        # 用于ML的处理后数据集
├── models/               # 保存的ML模型
├── notebooks/            # Jupyter笔记本用于分析
├── scripts/              # 命令行脚本
├── examples/             # 使用示例
├── tests/                # 单元测试
└── docs/                 # 文档

```

### 安装

```bash
# 克隆仓库
git clone <repository-url>
cd Electronic-density-of-states-of-quantum-well-structures

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Windows系统：venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 以开发模式安装包
pip install -e .
```

### 快速开始

#### 1. 定义量子阱结构

```python
from quantum_well.structures import QuantumWell

# 创建GaAs/AlGaAs量子阱
qw = QuantumWell(
    well_material='GaAs',
    barrier_material='AlGaAs',
    well_width=10.0,  # 纳米
    barrier_width=20.0,  # 纳米
    num_wells=1
)
```

#### 2. 使用DFT计算DOS

```python
from quantum_well.dft import DFTCalculator

calc = DFTCalculator(method='gpaw')
dos = calc.calculate_dos(qw)
dos.plot()
```

#### 3. 训练机器学习模型

```python
from quantum_well.ml import DOSPredictor

# 加载训练数据
predictor = DOSPredictor()
predictor.load_data('data/processed/training_set.h5')

# 训练模型
predictor.train(epochs=100, batch_size=32)
predictor.save('models/dos_predictor.pth')
```

#### 4. 预测新结构的DOS

```python
# 无需DFT的快速预测
predicted_dos = predictor.predict(qw)
predicted_dos.plot()
```

### 科学背景

#### 量子阱

量子阱是夹在具有较大带隙的不同半导体层之间的薄层半导体材料。电子在狭窄阱区的限制导致能级的量子化，形成离散的电子态。

#### 电子态密度

态密度（DOS）描述单位能量间隔内的电子态数量。对于量子阱，由于受限电子的二维性质，DOS呈现特征性的阶梯状特征。

#### DFT计算

密度泛函理论是一种用于计算材料电子结构的量子力学方法。虽然精确，但量子阱的DFT计算可能计算成本高昂，特别是在探索大参数空间时。

#### 机器学习加速

通过在DFT计算的结构数据集上训练神经网络，我们可以创建快速的代理模型，以比DFT快几个数量级的速度预测电子性质，从而实现量子阱设计的快速筛选和优化。

### 依赖要求

- Python >= 3.8
- NumPy, SciPy, Matplotlib
- PyTorch 或 TensorFlow
- ASE（原子模拟环境）
- GPAW 或其他DFT代码（可选）
- scikit-learn
- h5py

### 贡献

欢迎贡献！请随时提交问题或拉取请求。

### 许可证

MIT许可证

### 引用

如果您在研究中使用此代码，请引用：

```bibtex
@software{quantum_well_ml,
  title={量子阱结构的电子态密度：深度学习与DFT},
  author={您的姓名},
  year={2025},
  url={https://github.com/yourusername/quantum-well-dos}
}
```
