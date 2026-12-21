"""cstarnet: C*-algebra nets in PyTorch.

Implements the commutative C*-algebra net of Hashimoto, Wang & Matsui,
"C*-algebra Net: A New Approach Generalizing Neural Network Parameters to
C*-algebra", ICML 2022 (PMLR 162:8523-8534).
"""
from .basis import KernelBasis
from .net import CStarNet
from .baselines import HyperNet
from .noncommutative import MatrixAlgebraMLP, MatrixAlgebraLinear, DiagonalActivation, structure_mask

__all__ = ["KernelBasis", "CStarNet", "HyperNet", "MatrixAlgebraMLP", "MatrixAlgebraLinear", "DiagonalActivation", "structure_mask"]
__version__ = "0.1.0"
