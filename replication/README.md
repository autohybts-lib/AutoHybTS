# Reproducing the JSS article with AutoHybTS 1.0.0rc7

Use the [JSS reproduction guide](jss/README.md) and [offline API reference](jss/API.html).
From the root of this source release in a fresh Python 3.12 environment:

    python -m pip install -r replication/jss/requirements.txt .
    python replication/jss/replicate.py

## Archived work from rc5

The following scripts and results describe an earlier draft. They are retained
for provenance and do not generate the tables in the current paper.

Scripts and reference results of the article "AutoHybTS: Auditable Hybrid Time Series
Forecasting and Model Selection in Python". The reference run used AutoHybTS 1.0.0rc5
(commit `8592296`) and Python 3.13.

| Script | What it generates | Reference output |
|---|---|---|
| `usage_example.py` | The listings of Section 5, including Section 5.7 (search with every structure on the lynx series) | `outputs/usage_example.out` |
| `zhang.py SERIES OUTDIR` | Table 5: Zhang's (2003) configurations with ten seeds, under his protocol | `results/zhang_{sunspot,lynx,exchange}.json` |
| `all_families.py SERIES BUDGET OUT.json` | Table `tab:zhang_all`: automatic selection with all seven structures, budgets `small` and `medium` | `results/{sunspot,lynx,exchange}_{small,medium}.json` |
| `summ.py OUT.json` | A readable summary of one `all_families.py` result | none |

`SERIES` is `sunspot`, `lynx` or `exchange`; `BUDGET` is `small` or `medium`. Run the
scripts from this folder, since `all_families.py` imports `zhang.py`:

```bash
cd replication
python all_families.py lynx small lynx.json && python summ.py lynx.json
python zhang.py exchange .
python usage_example.py
```

## Data

`data/` holds the three series of Zhang (2003):

* `sunspot.year.csv` and `lynx.csv`: the Rdatasets copies of the R `datasets` series.
* `exchange_gbp_usd_1980_1993.csv`: US dollars per pound, Wednesday rate of each week
  from 1980 to 1993 (731 weeks), rebuilt from the Federal Reserve H.10 release
  (`build_exchange()` in `zhang.py`; SHA-256
  `9994759f94ca7eb60f1341c00c3036f710e56550f3c5756e8ba8bfecb4623f68`).

`zhang.py` loads the exchange rate with `get_data("gbp_usd_weekly")`, which downloads the
H.10 mirror to the AutoHybTS cache and checks the rebuilt series against the same
SHA-256; without network it falls back to the CSV. `usage_example.py` loads the sunspot
and lynx series with `get_data`. When the hosts are blocked, set
`AUTOHYBTS_OFFLINE_CSV=data` and both scripts read the CSV files in `data/` instead; the
values are the same. With AutoHybTS after 1.0.0rc5, `AUTOHYBTS_RDATASETS_DIR=data` does
the same inside the library: `get_data("sunspots")` and `get_data("lynx")` read
`data/sunspot.year.csv` and `data/lynx.csv`, checked through the cache manifest.

## Run time

With the `small` budget, `all_families.py` takes about 40 s on the lynx series, 2 min on
the sunspots and 7 min on the exchange rate on a two-core machine; with `medium`, the
exchange rate takes more than 12 min. Timings in the outputs differ between machines;
everything else is deterministic for a given AutoHybTS version.

The benchmark scripts of the article (`bench.py`, `analyze.py`) will join this folder
for version 1.0.0.

## Note on labels

After version 1.0.0rc5, the decomposition label reads `ma(kurtosis)` instead of
`ma(curtose)` and the fixed combination label reads `combination[...]` instead of
`combinação[...]`. Only the printed label changed: candidate identifiers, search and
selection are the same, so a run with a newer version matches the reference files once
those words are mapped.
