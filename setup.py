"""
Setup script for quantum well electronic structure package.

量子阱电子结构软件包的安装脚本。
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the contents of README file
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding='utf-8')

# Read requirements
requirements = []
with open('requirements.txt', 'r') as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith('#'):
            requirements.append(line)

setup(
    name='quantum-well-dos',
    version='0.1.0',
    author='Quantum Well Research Team',
    author_email='your.email@example.com',
    description='Electronic Density of States of Quantum Well Structures with Deep Learning',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/quantum-well-dos',
    packages=find_packages(),
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Physics',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],
    python_requires='>=3.8',
    install_requires=requirements,
    extras_require={
        'dev': [
            'pytest>=7.0.0',
            'pytest-cov>=3.0.0',
            'black>=22.0.0',
            'flake8>=4.0.0',
            'mypy>=0.950',
        ],
        'docs': [
            'sphinx>=4.5.0',
            'sphinx-rtd-theme>=1.0.0',
        ],
        'dft': [
            'gpaw>=22.8.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'qw-train=scripts.train_ml_model:main',
        ],
    },
    include_package_data=True,
    package_data={
        'quantum_well': ['data/*.json', 'data/*.csv'],
    },
    keywords='quantum wells, density of states, DFT, machine learning, semiconductor physics',
    project_urls={
        'Bug Reports': 'https://github.com/yourusername/quantum-well-dos/issues',
        'Source': 'https://github.com/yourusername/quantum-well-dos',
        'Documentation': 'https://quantum-well-dos.readthedocs.io',
    },
)
