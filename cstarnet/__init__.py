"""cstarnet: C*-algebra nets in PyTorch.

Implements the commutative C*-algebra net of Hashimoto, Wang & Matsui,
"C*-algebra Net: A New Approach Generalizing Neural Network Parameters to
C*-algebra", ICML 2022 (PMLR 162:8523-8534), the noncommutative matrix-algebra
and group-algebra nets of Hataya & Hashimoto (2023), the spectral truncation kernels of
Hashimoto, Hafid, Ikeda & Kadri (JMLR 2026), and a hypernetwork baseline.
"""
from .baselines import HyperNet
from .basis import KernelBasis
from .coupling import CouplingChoice, choose_coupling
from .functional import FunctionalKernelRidge, SpectralTruncationKernel, truncated_product
from .group import FiniteGroup, GroupAlgebraLinear, GroupAlgebraMLP
from .net import CStarNet
from .noncommutative import (
    DiagonalActivation,
    MatrixAlgebraLinear,
    MatrixAlgebraMLP,
    UnsharedMatrixAlgebraMLP,
    structure_mask,
)

__all__ = [
    "CStarNet",
    "CouplingChoice",
    "DiagonalActivation",
    "FiniteGroup",
    "FunctionalKernelRidge",
    "GroupAlgebraLinear",
    "GroupAlgebraMLP",
    "HyperNet",
    "KernelBasis",
    "MatrixAlgebraLinear",
    "MatrixAlgebraMLP",
    "SpectralTruncationKernel",
    "UnsharedMatrixAlgebraMLP",
    "choose_coupling",
    "structure_mask",
    "truncated_product",
]
__version__ = "0.6.0"
