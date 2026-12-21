"""cstarnet: C*-algebra nets in PyTorch.

Implements the commutative C*-algebra net of Hashimoto, Wang & Matsui,
"C*-algebra Net: A New Approach Generalizing Neural Network Parameters to
C*-algebra", ICML 2022 (PMLR 162:8523-8534), the noncommutative matrix-algebra
net of Hataya & Hashimoto (2023), and a hypernetwork baseline.
"""
from .baselines import HyperNet
from .basis import KernelBasis
from .net import CStarNet
from .noncommutative import DiagonalActivation, MatrixAlgebraLinear, MatrixAlgebraMLP, structure_mask

__all__ = [
    "CStarNet",
    "DiagonalActivation",
    "HyperNet",
    "KernelBasis",
    "MatrixAlgebraLinear",
    "MatrixAlgebraMLP",
    "structure_mask",
]
__version__ = "0.2.0"
