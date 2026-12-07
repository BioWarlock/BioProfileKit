# BioProfileKit
[![Python: 3.13+](https://img.shields.io/badge/Python-3.13%2B-green.svg)](https://www.python.org/downloads/release/python-3130/) [![License: MIT](https://img.shields.io/badge/License-MIT-darkred.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24836212.svg)](https://doi.org/10.5281/zenodo.24836212)
[![pages-build-deployment](https://github.com/BioWarlock/BioProfileKit/actions/workflows/pages/pages-build-deployment/badge.svg?branch=main)](https://github.com/BioWarlock/BioProfileKit/actions/workflows/pages/pages-build-deployment)
[![GitHub release](https://img.shields.io/github/v/release/BioWarlock/BioProfileKit.svg?label=Release&color=darkred)](https://github.com/BioWarlock/BioProfileKit/releases)
[![PyPI](https://img.shields.io/pypi/v/bioprofilekit.svg?label=PyPI&color=green)](https://pypi.org/project/bioprofilekit)
![PyPI - Status](https://img.shields.io/pypi/status/bioprofilekit.svg?label=Status&color=green)
[![Downloads](https://img.shields.io/pepy/dt/bioprofilekit?label=Downloads&color=green)](https://pepy.tech/project/bioprofilekit)
[![Conda](https://img.shields.io/conda/vn/bioconda/bioprofilekit.svg?label=Bioconda&color=green)](https://bioconda.github.io/recipes/bioprofilekit/README.html)
[![bio.tools](https://img.shields.io/badge/bio.tools-bioprofilekit-green)](https://bio.tools/bioprofilekit)


## Overview

BioProfileKit is a domain-specific bioinformatics profiling tool for tabular biological data. It generates self-contained, interactive HTML reports covering exploratory data analysis, biological sequence profiling, and metadata validation — designed to be accessible to scientists without extensive data science skills.

Example report: [BioProfileKit Example](https://biowarlock.github.io/BioProfileKit/)

### Features

**Column-level EDA**
- Automated column type inference (numeric, categorical, sequence, metadata)
- Distributional metrics and quality flags per column type
- Numeric quality metrics: IQR, outlier detection (adjusted IQR, modified Z-score, standard Z-score), zero/negative/infinity counts
- Categorical imbalance metrics: class imbalance ratio, rare category detection, near-zero variance, top-1/top-5 coverage
- Collapsible filter bar with text search and quality flag toggles (AND/OR logic)

**Dataset-level EDA**
- Correlation and pairwise structure analysis: Pearson (numeric), Cramér's V (categorical), Eta² (mixed), combined association heatmap
- Duplicate detection with grouped duplicate-row reporting
- Missing value analysis: missingness matrix and per-column missing-value counts (missingness-mechanism tests such as Little's MCAR test are in progress)
- Target/feature analysis: feature–target association ranking, mutual information (with top-relationship plots), class balance
- Distribution overview: box plots and scatter matrix of numeric columns
- Interactive Plotly visualizations

**Biological Sequence Profiling**
- DNA/RNA: GC content, nucleotide distribution, k-mer frequencies, AT/GC skew, ambiguous base ratio, dinucleotide O/E ratios, codon completeness, low-complexity entropy, reverse complement duplicate detection
- Protein: amino acid composition and distribution, physicochemical properties (GRAVY, aliphatic index, charge, isoelectric point, instability index, and more)
- Sequence logos (WebLogo) for DNA/RNA and protein columns
- Configurable k-mer size and top-N reporting

**Biological Metadata Validation**
- Organism name and taxonomic identifier verification against NCBI Taxonomy (Cython-accelerated), with taxonomic composition sunburst plots
- UniProt validation against Swiss-Prot or TrEMBL, with per-column match badges
- Functional annotation validation against GO terms or COG categories, with summary plots
- Measurement column detection: units in column headers (e.g. `weight [kg]`) or in values (e.g. `5 mg/L`)
- Controlled vocabulary checks against official databases; reference data is cached locally and refreshed on a configurable schedule (see [Reference Data](#reference-data))

**Data Quality Assessment**
- Automated pass/warning/fail checks grouped by category (e.g. missingness, duplicates, sequence validity, taxonomy, functional annotation)
- Overall quality banner plus per-category and per-check summaries, with deep links into the relevant report section

**Interactive HTML Reports**
- Self-contained report folder (multi-page HTML with bundled assets) that opens in any browser, no server required
- Dynamic column filtering with quality flag toggles
- Colorblind-safe theme (Okabe-Ito palette) with persistent toggle
- WCAG AA accessible

## Project Structure

```
BioProfileKit/
├── src/
│   ├── analysis/            # Column-level and dataset-level EDA
│   ├── biological/          # Sequence profiling and metadata validation (taxonomy, UniProt, GO/COG)
│   ├── cli/                 # CLI entry points (bioprofilekit, bioprofiledata) and report writer
│   ├── cython_wrapper/      # Cython-accelerated components
│   ├── data_utils/          # File I/O and remote reference-data access/caching
│   ├── enums/               # Shared enums and controlled vocabularies
│   ├── models/              # Data models per column type
│   ├── quality_assessment/  # Automated data-quality checks and report aggregation
│   ├── static/              # Static assets (CSS, JS, images) bundled into generated reports
│   └── templates/           # Jinja templates for reports
├── tests/
│   ├── unit/                # Unit tests per module
│   └── integration/         # End-to-end report-generation tests
├── benchmark/               # Benchmark data preparation (controlled anomaly injection)
└── docs/                    # Example report served via GitHub Pages
```

## Web Application

BioProfileKit is also available as a hosted web service at [bioprofilekit.computational.bio](https://bioprofilekit.computational.bio/), for users who prefer not to install the CLI locally or who need to profile larger datasets without waiting on local report rendering. It wraps the same CLI core behind a Vue 3/TypeScript frontend and a FastAPI backend, runs analyses as jobs on de.NBI cloud infrastructure (Kubernetes), and authenticates via Keycloak/de.NBI AAI.

Bugs and feature requests specific to the web service (login, upload, job page, report display, REST API) belong in the [BioProfileKit-Frontend repository](https://github.com/BioWarlock/BioProfileKit-Frontend/issues). Issues with report content or the CLI belong here.

### Feedback / de.NBI User Survey

BioProfileKit is a service of [de.NBI](https://www.denbi.de), the German Network for Bioinformatics Infrastructure. Your feedback helps us improve BioProfileKit and secures continued funding for the de.NBI service portfolio. Please take a few minutes to fill in the **[de.NBI user survey](https://www.surveymonkey.de/r/denbi-service?sc=bigi&tool=bioprofilekit)**.


## Installation

Requires Python 3.13 or newer.

**From PyPI**

```bash
pip install BioProfileKit
```

Prebuilt wheels are available for CPython 3.13 and 3.14 on Linux (x86-64, ARM64), macOS (x86-64, ARM64) and Windows (x86-64). On other platforms, pip builds from the source distribution, which requires a C compiler for the Cython extensions.

**From source**

Building from source requires a C compiler (for the Cython extensions).

```bash
make install
```

**Manual installation from source**
```bash
pip install -e .
python setup.py build_ext --inplace
```


## Usage

Supports `.csv`, `.tsv`, `.json`, and `.parquet` as input formats.

```bash
bioprofilekit -i input.csv

Options:
  -i,  --input PATH                  Input file (.tsv, .csv, .json, or .parquet)  [required]
  -t,  --tax                         Enable taxonomy analysis
  -u,  --uniprot [swissprot|trembl]  Enable UniProt validation against Swiss-Prot or TrEMBL
  -f,  --func [cog|go]               Functional annotation validation (COG or GO)
  -tc, --target_column TEXT          Target column for further analysis
  -k,  --kmer INTEGER                K-mer size for sequence analysis  [default: 3]
  -n,  --top_n INTEGER               Top N entries for reporting  [default: 20; max: 20]
  -h,  --help                        Show this message and exit.
```

### Output

Results are written to `<input_name>_renders/` in the current working directory:

```
<input_name>_renders/
├── index.html                # Landing page with the data-quality summary
├── numeric_data.html         # Dataset overview
├── columns.html              # Per-column profiles
├── general_statistics.html   # Correlations, missing values, target analysis
├── results.json              # Machine-readable results and run parameters
└── static/                   # Bundled CSS, JS (incl. Plotly) and assets
```

Open `index.html` in a browser to view the report.

> [!WARNING]  
> For high-dimensional datasets with many columns, report rendering times may increase significantly. In such cases, the hosted web application at https://bioprofilekit.computational.bio/ is recommended.

## Reference Data

Taxonomy, GO, COG, and UniProt Swiss-Prot/TrEMBL reference data (used by `-t`/`-f`/`-u`) are downloaded on first use and cached locally — by default under `~/.local/share/bioprofilekit` (Linux/macOS), configurable via the `BPK_CACHE_DIR` environment variable. Each cache is considered fresh for 30 days and re-downloaded automatically once it expires.

To refresh the cache explicitly, ahead of time or outside of a report run:

```bash
bioprofiledata --all              # Taxonomy, GO, COG, and UniProt Swiss-Prot
bioprofiledata --tax --go         # only selected datasets
bioprofiledata --all --force-refresh   # ignore cache freshness

Options:
  --tax             Update NCBI Taxonomy
  --go              Update Gene Ontology
  --cog             Update COG groups
  --uniprot         Update UniProt Swiss-Prot
  --all             Update Taxonomy, GO, COG and Swiss-Prot ("not TrEMBL")
  --force-refresh   Update even if cache is still fresh
  -h, --help        Show this message and exit.
```

## Testing

```bash
pip install -e ".[dev]"
python setup.py build_ext --inplace
pytest --cov=src
```

CI (GitHub Actions) runs the test suite on pushes and pull requests to `main` and requires at least 70% coverage.

## Contributing

Contributions are welcome. For bug reports, feature requests, or enhancements, please open an issue or submit a pull request. For major changes, open an issue first to discuss alignment with project goals.

Please read the [`CODE OF CONDUCT`](CODE_OF_CONDUCT.md) for contribution guidelines.


## License

Licensed under the MIT license ([LICENSE](LICENSE) or https://opensource.org/licenses/MIT).
Unless explicitly stated otherwise, any contribution intentionally submitted for inclusion in BioProfileKit shall be licensed under the same terms.


## Contact

For inquiries or support, reach out via GitHub Issues or Discussions.
