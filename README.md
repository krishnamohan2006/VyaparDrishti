# NiryatRakshak-AI

Machine learning system for forecasting how a potential EU-USA free trade agreement could affect Indian manufacturing exports, with scenario simulation and policy-response exploration.

## Why This Project Matters

This project turns trade-policy questions into measurable scenario outputs.

- It estimates where India is most exposed to trade diversion by sector.
- It compares baseline versus FTA futures through 2035.
- It supports policy experiments (for example, India-EU or India-USA response options) in an interactive dashboard.

## What Is Implemented

- Real-data ingestion and calibrated fallback generation in src/data_engine.py
- Notebook generation pipeline in build_notebook.py
- Scenario simulator and interactive dashboard in dashboard/app.py
- Pre-generated artifacts in data/ and outputs/

## Repository Layout

```text
NiryatRakshak_AI/
	build_notebook.py
	NiryatRakshak_AI_Kaggle.ipynb
	tradeshield-ran.ipynb
	src/
		data_engine.py
	dashboard/
		app.py
	data/
		wdi_real.csv
		imf_dots_bilateral.csv
		master_panel.csv
	outputs/
		bilateral_trade.csv
		impact_summary.csv
		master_panel.csv
		model_comparison.csv
		scenario_projections.csv
		sector_panel.csv
		wdi_data.csv
	requirements.txt
```

## Tech Stack

- Python 3
- Data and numerics: pandas, numpy
- API access: requests
- ML and causal inference: xgboost, shap, torch, torch-geometric, econml, stable-baselines3, gymnasium, scikit-learn
- Visualization and app: plotly, streamlit
- Notebook support and export: kaleido

## Data Sources Used

- World Bank WDI API for macro indicators
- IMF DOTS API for bilateral trade series
- WTO tariff profile values (encoded in project configuration)
- CEPII-style gravity distance values (encoded in project configuration)
- DGCIS-style sector share assumptions (encoded in project configuration)
- Literature-based trade elasticities (encoded in project configuration)

The code is designed with fallback logic so analysis can still run when live APIs are unavailable.

## Verified Runtime Status (This Workspace)

The following paths were executed and validated on Windows in this workspace:

1. Notebook generation
	 - Command: python build_notebook.py
	 - Result: success, notebook written with 24 cells
2. Data-engine pipeline smoke test
	 - Built train and scenario datasets from src/data_engine.py
	 - Output observed: train_rows=216, scenario_rows=99, train_cols=54
3. Dashboard startup
	 - Streamlit app started successfully and bound to port 8502
	 - Process was then terminated intentionally after validation

## How To Run

### Option A: Dashboard Only (Fastest)

Use this when you want to explore scenarios immediately.

```powershell
cd NiryatRakshak_AI
python -m pip install -r requirements.txt
streamlit run dashboard/app.py
```

What happens:
- The dashboard first tries to read local CSVs from data/
- If local CSVs are absent, it tries live IMF data
- If API access fails, it falls back to calibrated synthetic data

### Option B: Rebuild the Kaggle Notebook Artifact

```powershell
cd NiryatRakshak_AI
python build_notebook.py
```

This rewrites NiryatRakshak_AI_Kaggle.ipynb from the builder script.

### Option C: Programmatic Data Pipeline Use

```python
from src.data_engine import TradeDiversionDataset

d = TradeDiversionDataset(cache_dir="data/cache", fta_scenario_year=2027)
train_df, scenario_df = d.build_ml_dataset()
```

## Output Files and What They Mean

- outputs/impact_summary.csv
	- Sector-level 2035 baseline versus FTA comparison
- outputs/model_comparison.csv
	- Model-wise evaluation and diagnostic metrics
- outputs/scenario_projections.csv
	- Yearly projections by sector and scenario
- outputs/sector_panel.csv
	- Expanded sector-country-time panel used in scenario analytics
- outputs/bilateral_trade.csv and outputs/wdi_data.csv
	- Supporting bilateral and macroeconomic datasets

## Measured Impact Highlights (From Current Outputs)

Using outputs/impact_summary.csv and outputs/model_comparison.csv in this workspace:

- Total manufacturing exports in 2035
	- Baseline: 95.993 billion USD
	- EU-USA FTA scenario: 92.543 billion USD
	- Net change: -3.450 billion USD (about -3.594%)
- Most vulnerable sector by percentage change
	- Textiles and Apparel: -11.284%
- Most resilient sector
	- Pharmaceuticals: 0.000%
- Model comparison snapshot
	- XGBoost plus SHAP: R2 about 0.987
	- LSTM plus Attention: R2 about 0.695

Interpretation:
- The simulated shock is concentrated in tariff-sensitive sectors.
- High-elasticity sectors absorb most downside.
- Technology-intensive and zero-tariff sectors show higher resilience.

## Policy-Relevant Value

NiryatRakshak-AI can create impact through:

- Early-warning analytics for sector-specific vulnerability
- Comparable scenario design for policy teams before negotiations conclude
- Transparent model outputs with explainability components (SHAP and causal methods)
- Interactive communication of risk and mitigation choices via Streamlit

## Assumptions and Limitations

- Several policy parameters are encoded from literature and reference reports rather than fetched dynamically every run.
- Some outputs are scenario-model estimates, not causal claims about future real-world outcomes.
- Quality depends on coverage and freshness of source data and configuration assumptions.
- Deep model performance can vary across hardware and package versions.

## Suggested Reproducibility Workflow

1. Create a clean virtual environment.
2. Install requirements from requirements.txt.
3. Run build_notebook.py.
4. Start streamlit run dashboard/app.py.
5. Export CSVs from dashboard or notebook output cells.
6. Version the generated outputs for each scenario run.

## Core Files to Read First

- src/data_engine.py
- dashboard/app.py
- build_notebook.py
- outputs/impact_summary.csv
- outputs/model_comparison.csv

## License and Academic Use

This repository is structured as an academic/research implementation. Verify source citation, methodological assumptions, and policy interpretation before external publication or official advisory use.
