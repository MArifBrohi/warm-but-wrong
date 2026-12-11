# Reproducibility levels

## 1 · Aggregate inspection and plots

`python tools/check_candidate.py` checks the saved aggregate inventories, including 212 evaluation-job records,
19 primary tests across two families, the secondary families, and 2,008 descriptive rows.
`python plotting/render_aggregate.py --out-dir build/aggregate` regenerates the example aggregate plot.
The [results provenance](../results/provenance.json) ties the staged tables to the canonical analyses and audit.

## 2 · Statistical methods

Both open the included immutable plans and use generated fixture IDs for local tests. Follow the
[analysis guide](ANALYSIS.md) for dependency setup and commands. In same-workstation tests, the release editions
matched the canonical implementations across all 19 primary tests and applicable secondary and descriptive outputs
on identical simulations. This evidence covers exercised paths. Exact historical reproduction still requires the
authorized cohorts, raw result files, paired gate evidence and the frozen configuration. The existing exact-source
fixture runner remains available for an independently obtained, checksum-verified historical source tree.

## 3 · Experimental method and exact reruns

The [dependency audit](../manifests/research-dependencies.tsv) identifies project files, pinned upstream components and
unavailable or restricted inputs. The [data matrix](../manifests/data-reproducibility.tsv) distinguishes independent
acquisition from exact matches. Trainer, evaluation and rewriting workflows still need the specified rights, data
and model artifacts and an independently validated compute environment. The local release checks did not launch them.
