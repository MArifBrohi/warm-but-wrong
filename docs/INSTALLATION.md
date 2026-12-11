# Installation

Start from an authorized checkout of this private repository.
From its root, with Python 3.11 or newer, run the standard-library checks:

    python tools/check_candidate.py
    python -m unittest discover -s tests -v
    python plotting/render_aggregate.py --out-dir build/aggregate

For the CPU statistical workflows, create an isolated Python 3.14 virtual environment and install
[the minimal direct dependencies](../environment/requirements-statistics.txt) from a package source with the required
versions. A fresh Linux x86-64 virtual environment on the university host installed the recorded direct versions
from PyPI. The [resolved version list](../environment/statistics-resolved-linux-x86_64.txt) records the exact package
versions used by that same-host check. Compare the [historical environment](../environment/README.md) to this test setup.

    python -m venv .venv
    python -m pip install -r environment/requirements-statistics.txt

Run the pip line using the activated virtual environment. The dependency file records the tested direct versions.
Independent-host, operating-system and hardware verification remain open. Full training and evaluation also require the
[documented external implementation](TRAINING.md), exact authorized inputs, base snapshots, and compatible hardware.
