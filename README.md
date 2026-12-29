# Information Geometry of the Finite-Horizon Modified Omori–Utsu Manifold

Standalone symbolic verification, real-data analysis, and figure/table reproduction code accompanying:

> **G. Abellán**, *"Information Geometry of the Finite-Horizon Modified Omori–Utsu Manifold: Singular Boundary-Layer Curvature, Dual Connections, and Geodesic Analysis of Earthquake Sequences"* (submitted to *Information Geometry*, Springer).

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── usgs_venezuela_2026.csv
│   ├── usgs_turkey_2023.csv
│   ├── usgs_maule_2010.csv
│   ├── usgs_tohoku_2011.csv
│   ├── usgs_ridgecrest_2019.csv
│   └── usgs_kumamoto_2016.csv
├── scripts/
│   ├── 01_symbolic_geometry.py
│   └── 02_generate_figures_and_tables.py
└── results/
    ├── real_usgs_geodesic_summary.csv
    ├── fig1_curvature_landscape.png
    ├── fig2_alpha_curvature_skewness.png
    ├── fig3_geodesic_atlas.png
    └── fig4_cramer_rao_breakdown.png
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Verify all analytical theorems (Theorems 1–3, Proposition 1) and high-precision checks
python3 scripts/01_symbolic_geometry.py

# 2. Reproduce Table 1, all 4 figures, BVP diagnostics, and 2,000-trial Monte Carlo calibration
python3 scripts/02_generate_figures_and_tables.py
```

## Data Source

All six earthquake catalogs in `data/` were retrieved from the publicly available **USGS ANSS Comprehensive Earthquake Catalog (ComCat)** (<https://earthquake.usgs.gov/earthquakes/search/>, accessed December 2026).

## License

MIT License (code); USGS ComCat catalogs are in the public domain.
