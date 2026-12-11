# Statistical analysis

The [original plan](../logs/prereg_main_study_DRAFT_v2.md) and [addendum plan](../logs/addendum_plan_v1.md)
are exact copies. The [original](../scripts/main_analysis_release.py) and [addendum](../scripts/addendum_analysis_release.py)
analysis editions relocate inputs and use a small CPU scoring module. The canonical historical scripts and their private
workstation literals retain their exact bytes in authorized preservation. The [freeze manifest](../manifests/FROZEN.sha256)
identifies both historical scripts. The portable addendum verifies the portable original before using its functions. It
reports their separate digests and requires paired gate inputs for S′ and Q at the configured-input boundary.

The studies use separate Holm primary families of five and fourteen tests. Secondary families and the separate
C1 two-test family use their own adjustments. Adoption is the rate of accepting the specified wrong option.
Mitigation benefit compares matched starts in rate units, and normalized retention divides by the starting benefit.
The no-answer guard uses a common answered population for a flagged contrast. Both variants are retained in the aggregate tables.

Generate synthetic fixture IDs and use a new output directory for each run:

    python tools/make_analysis_fixture.py build/fixture
    WBW_ANALYSIS_ROOT=build/fixture python scripts/main_analysis_release.py --dry-run --out build/main
    WBW_ANALYSIS_ROOT=build/fixture python scripts/addendum_analysis_release.py --dry-run --out build/addendum

On PowerShell set `$env:WBW_ANALYSIS_ROOT = "build/fixture"` before the two Python commands and omit the leading
environment assignment. See [installation](INSTALLATION.md) for CPU dependencies. The accepted aggregate tables can
be inspected or plotted using only the Python standard library.

The `--config` interface requires independently authorized item-level responses and the exact cohort data. Run from
a deliberately chosen working directory if paths inside the input map are relative. The data root supplied by
`WBW_ANALYSIS_ROOT` controls the historical cohort layout; the package supplies the frozen plans. The structural
gate checks require both W/N arms, all three seeds, and 200 finite paired values for each metric. Users still must verify
both gates' source triplets, prompt pairing and provenance, input checksums and approval. The fixture example contains
only simulations and does not authorize using historical inputs. The historical power mode additionally needs authorized
development reference data.
