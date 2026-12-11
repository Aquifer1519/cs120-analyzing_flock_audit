# CS120 Final Analysis

Python analysis of Joliet Junior College and Lincoln Land Community College
audit CSV exports. The scripts classify search reasons, summarize completeness,
and export aggregate statistics. The CSVs can be found here <https://doi.org/10.15139/S3/KQTPLP>

## Setup

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install pandas numpy
```

## Usage

Place source CSV files under `data/`, then run:

```powershell
python data/analyze.py
```

The analysis writes aggregate CSV files to `analysis_output/`. Source data and
generated outputs are intentionally excluded from Git.
