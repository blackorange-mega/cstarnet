![cstarnet logo: a star with C* inside, in a network of nodes](assets/logo.png){ width="180" align=right }

# cstarnet

C\*-algebra nets in PyTorch. A C\*-algebra net replaces each weight of a neural network by an
element of a C\*-algebra:

- over **C(Z)**, the continuous functions on a space Z, one network becomes a continuous family of
  networks indexed by z, trained so that nearby members share information
  (Hashimoto, Wang & Matsui, ICML 2022);
- over **d × d matrices**, d networks are coupled through the matrix product
  (Hataya & Hashimoto, 2023);
- over the **group C\*-algebra** of a finite group, layers are group convolutions and the network
  is equivariant (same paper).

`cstarnet` implements all three and the spectral truncation kernels for function-valued data
(Hashimoto, Hafid, Ikeda & Kadri, JMLR 2026), together with a hypernetwork baseline, a
diagnostic of how strongly the nodes are coupled, and a helper that sets the coupling directly.

```bash
pip install cstarnet
```

Start with the [tutorial](tutorial.md). The [results](results.md) page summarises what the
experiments in the repository found, including where the method does and does not help.

Cite the software as: Ghasedi, A. *cstarnet: C\*-algebra nets in PyTorch*. Zenodo. https://doi.org/10.5281/zenodo.25507828 (this DOI always points to the latest version).
