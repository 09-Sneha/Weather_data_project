# Weather Data Insights (NumPy & Pandas)

This repository contains a small weather analysis project using NumPy and Pandas.

## Structure
- `data/` - contains `weather_data_2025.csv` (synthetic dataset)
- `src/` - contains `analysis.py` (standalone analysis script)
- `notebooks/` - contains `analysis.ipynb` (Jupyter notebook with explanations and cells)
- `outputs/` - where analysis produces `summary.txt`, processed CSV, and plots
- `README.md` - this file

## How to run
1. Create a virtual environment and install dependencies:
   ```bash
   pip install pandas numpy matplotlib jupyter
   ```
2. Run the notebook:
   ```bash
   jupyter notebook notebooks/analysis.ipynb
   ```
   or run the script:
   ```bash
   python src/analysis.py
   ```