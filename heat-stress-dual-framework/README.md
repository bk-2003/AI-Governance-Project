# Karachi heat-stress early warning with dual-framework governance

AI Risk & Governance semester project, FAST-NUCES Karachi (MS Data Science).
Team: Bushra Khan (25K-8027) and Arooba Minhas (25K-8016).

The project forecasts daily maximum temperature, minimum temperature and heat index for Karachi up to 14 days ahead, and governs every step of the pipeline under two regimes at once: the NIST AI RMF (with the NIST Privacy Framework for personal data) and the EU AI Act, used as a voluntary reference standard. Each data check, model risk and evidence file carries a reference to both, and a crosswalk counts what each framework covers and where they overlap.

## What is in this repository

| Folder | Contents |
|---|---|
| `notebooks/HeatStress_DualFramework_Governance.ipynb` | The full pipeline in Google Colab: ERA5-Land data, governance checks, bias correction to the airport station, Track 1 and Track 2 forecasters, full evaluation, LSTM comparison, model cards, 14-day outlook, governance (alert policy, monitoring, risk register, traceability, audit log) and the NIST ↔ EU crosswalk (Part 11.7) |
| `notebooks/Dashboard_Streamlit_Launcher.ipynb` | Starts the live Streamlit dashboard in Colab |
| `app/heat_stress_dashboard.py` | The Streamlit dashboard (reads the project folder the notebook writes to Google Drive) |
| `dashboard/heat_stress_dashboard.html` | Self-contained results dashboard; open it in Chrome, works offline |
| `dashboard/page/index.html`, `dashboard/data/` | The dashboard page and the CSV files it draws |
| `src/crosswalk.py` | Joins the NIST and EU mappings of the two exported runs into one crosswalk |
| `src/export_dashboard_data.py` | Writes the dashboard CSV files |
| `src/build_standalone_dashboard.py` | Builds the offline HTML dashboard |
| `outputs/` | Crosswalk results: data checks, risk register and evidence files with both references, and `coverage_summary.json` |
| `report/` | IEEE conference report (LaTeX for Overleaf, figures, PDF) |

## Main results

- Bias correction: hot-day maximum-temperature bias on the unseen years 2019–2025 went from −2.86 °C (raw ERA5-Land) to −0.23 °C after the two-stage correction.
- Forecast: at lead day 1, Track 2 (Ridge correction of the ECMWF forecast) has a max-temperature MAE of 0.89 °C against 0.93 °C for Track 1. Its high (90 %) estimate caught 15 of 20 heat-alert days in 2024–2025, with 27 false alarms that a person reviews.
- LSTM: on test years 2022–2025 its average error matches Ridge, Random Forest and XGBoost, but it caught none of the 26 alert days.
- Governance: 21 of 21 NIST requirements and 11 of 11 EU AI Act requirements have their evidence file. Of 28 evidence files, 14 are cited by both frameworks, 10 by NIST only and 4 by the EU AI Act only. All 12 data checks and all 14 risks carry both references. Both audit-log hash chains verify.

Evidence being present shows that a control produced its file. It does not show that the control works.

## How to run

1. Open `notebooks/HeatStress_DualFramework_Governance.ipynb` in Google Colab and run all cells. It uses a Google Drive folder (`MyDrive/heat-stress-thesis` by default, set in Part 0) and, with `REUSE = True`, reloads saved results after checking their SHA-256 fingerprints.
2. Optional: run `notebooks/Dashboard_Streamlit_Launcher.ipynb` for the live dashboard.
3. To rebuild the offline dashboard from the crosswalk outputs:
   ```
   pip install -r requirements.txt
   python src/export_dashboard_data.py
   python src/build_standalone_dashboard.py --d3 path/to/d3.min.js   # d3 v7, e.g. from `npm pack d3@7`
   ```

The notebook cells that changed for the dual-framework version have no saved outputs; run the notebook once to fill them.

## Data sources

ERA5-Land hourly reanalysis through the Open-Meteo archive (Copernicus C3S, CC BY 4.0), NOAA NCEI station 41780099999 (Jinnah International Airport), ECMWF IFS 0.25° forecasts through Open-Meteo, and heat levels from the 2017 Karachi Heatwave Management Plan. No personal data is collected or processed.
