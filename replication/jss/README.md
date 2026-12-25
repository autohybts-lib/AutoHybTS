# AutoHybTS 1.0.0rc7 | Reproducing the JSS article

From the root of the rc7 repository or extracted source distribution on Linux,
use a fresh environment with CPython 3.12.16 (reference platform: x86-64).

    python -m venv .venv
    .venv/bin/python -m pip install -r replication/jss/requirements.txt .
    .venv/bin/python -m pip check
    .venv/bin/python replication/jss/replicate.py

For a standalone copy of this folder, replace the dot in the install command
with the path to the supplied rc7 source archive or wheel and adjust the paths
to this folder. The version check rejects an unrelated installation.
Open API.html locally to read the help. To regenerate it after installation,
run python replication/jss/build_help.py in the activated environment.

## How to verify the results

Each invocation creates a separate temporary directory and prints its path.
The runner copies the inputs, verifies the data and executes each script in
its own process. It limits numerical libraries to one thread. Only run trusted
sources: run.py executes the interactive Python inputs in examples.tex.
The first download requires internet access unless both annual CSV files
are already present next to the scripts. Copy the printed results directory
before the operating system cleans temporary files.

- Section 5. The 18 interactive inputs in examples.tex exclude the installation
  command. The runner compares the output to reference_05.txt. check_tables.py
  also checks the 16 displayed outputs against the TeX excerpts.
- Section 6.1. exemplo02.py prints the search and selection splits, paired
  losses and audit. referencia_02.txt is the reference. Table 4 gives each
  gain before aggregating across origins. A median gain and a relative change
  in mean MASE are distinct summaries.
- Section 6.2. exemplo23.py prints decisions, splits and finalist test scores.
  referencia_23.txt records the output. Table 5 is reconstructed from the selected
  models and fixed orders. table5_reference.csv contains unscaled rc6 MSEs at
  15 significant digits. Only the exchange row is multiplied by 100000 for display.
- The comparison uses the rc6 outputs. Only the two version lines and the two
  version-dependent protocol hashes in tutorial 02 change. The search protocol
  includes the package version, and the selection protocol includes the search
  hash. Scores, decisions and candidate identifiers must match exactly. A mismatch returns a nonzero exit status.
  Inspect differences before revising any baseline. Numerical behavior may vary
  across platforms, dependency versions and numerical libraries.
- Table 1 uses software_sources.md. Table 2 follows the numbered tutorials in
  notebooks/en/README.md. Table 3 describes the subpackages and the exports in
  src/autohybts/__init__.py. The three schematic figures are supplied as TikZ
  sources with the article. They do not require model output.

## Inputs and provenance

The examples adapt tutorials 02 and 23 in notebooks/en/ under the repository's
MIT license. The original rc6 tutorials are available at
https://github.com/autohybts-lib/AutoHybTS/tree/v1.0.0rc6/notebooks/en .
The synthetic series uses seed 42. prepare_annual.py obtains and checks
sunspot.year and lynx from the R datasets package via Rdatasets. For offline
use run python replication/jss/prepare_annual.py on a connected machine
and transfer the two verified files. See the upstream notes:
https://vincentarelbundock.github.io/Rdatasets/#license
https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/lynx.html
https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/sunspot.year.html

The exchange input comes from the Federal Reserve H.10 release via
https://github.com/datasets/exchange-rates . The package checks the SHA-256
of the derived weekly levels, not the changing daily file. Preserve LF line
endings. To rebuild from daily observations instead of the supplied CSV:

    AUTOHYBTS_REBUILD_H10=1 .venv/bin/python replication/jss/replicate.py

The weekly series has 731 observations in dollars per pound. Each week ends
on Wednesday. The last available inverted rate is retained. The example
takes base-10 logarithms of lynx and exchange levels. The hashes printed by
exemplo23.py refer to the transformed analysis inputs.
