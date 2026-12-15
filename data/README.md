# Data

Five real public tables are included for the held-out real-table settings (numeric columns only are used):

| File | Table | Public source |
|---|---|---|
| housing.csv | California housing | StatLib / scikit-learn `fetch_california_housing` |
| taxis.csv | NYC taxi trips (sample) | seaborn sample data `taxis` |
| titanic.csv | Titanic passengers | seaborn sample data `titanic` |
| gapminder_with_codes.csv | Gapminder indicators | Gapminder / plotly sample data |
| planets.csv | Exoplanets | seaborn sample data `planets` |

Not redistributed (obtain them yourself, then place them in this folder):

- `original.xlsx` (the base paper's artificial dataset) and `CASCrefmicrodata12.csv` (the CASC census reference microdata), used only by `experiments.py`, `validate_json.py` and the development runs. See Domingo-Ferrer, Muralidhar and Martinez (2025) for the sources.
- `diamonds.csv` and `mpg.csv` (seaborn / ggplot2 sample data), used by the development runs in `experiments.py`.

The 50 simulated tables are generated in code from fixed seeds and need no files.
