# Environment

The standard-library quick start and vector illustrations were locally tested with Python 3.14.4. The recommended minimum for the candidate's stdlib interface is Python 3.11; a separate 3.11 test has not yet been performed.

The historical dependency set is recorded in requirements-analysis.txt and observed-lab.json. The CPU-portable editions additionally have a minimal requirements-statistics.txt. A fresh same-host Python 3.14 virtual environment obtained the direct CPU dependencies from PyPI using binary wheels. The resolved versions for that check are in statistics-resolved-linux-x86_64.txt. Other Python and OS combinations and the historical GPU environment still need verification. The local GPU environment used PyTorch with CUDA 13.2, BF16 and an NVIDIA RTX 4000 Ada Generation. Driver and OS fields, plus training/plotting libraries, are in observed-lab.json. Aggregate rendering does not require CUDA or matplotlib.
