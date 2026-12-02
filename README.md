<div align="center">

  <h1>UK Electricity Demand Forecast</h1>

  <p>
    Forecasts tomorrow's national electricity demand every evening
  </p>

<p>
<a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" />
  </a>
  <a href="https://github.com/Onafuwadav/uk-electricity-demand-forecast/actions/workflows/daily-forcaster.yml">
    <img src="https://github.com/Onafuwadav/uk-electricity-demand-forecast/actions/workflows/daily-forcaster.yml/badge.svg" alt="Daily forecaster" />
  </a>
</p>

<h3>
  <a href="https://onafuwadav.github.io/uk-electricity-demand-forecast/">See today's forecast</a>
</h3>
</div>



## About the Project

Every evening the model forecasts the next day's GB national demand for all 48 half-hours and compares itself with NESO's official day-ahead forecast and a simple "tomorrow = today" baseline

Inputs for each forecast:
- Today's half-hourly demand data from Elexon BMRS API
- Calendar: day of the week, bank holiday, Christmas period and time of year (sin/cos)
- England's school holidays
- Tomorrow's weather forecast from Open-Meteo: temperature, heating degrees and solar, averaged over 12 cities weighted by population

Uses Ridge regression with gradient boosting on errors and fitted on the last 2 years of demand data. Demand is lined up by UK clock time, so the clock change days still fit

Started as University of Nottingham coursework (the original code is in [`old_code/`](old_code/)), then rebuilt with live API data, weather, a daily automated forecast and tests

### Tech Stack

[![Python][python-badge]][python-url] [![scikit-learn][sklearn-badge]][sklearn-url] [![pandas][pandas-badge]][pandas-url] [![NumPy][numpy-badge]][numpy-url]

## Getting Started

### Installation
```bash
git clone https://github.com/Onafuwadav/uk-electricity-demand-forecast.git
cd uk-electricity-demand-forecast
pip install -r requirements.txt
```

### Run
```bash
python src/live.py daily                       # --force --retrain              
python src/live.py site 
python experiments/compare_features.py         # --models --years 
python experiments/compare_gap_fill.py     
pytest -q  
```

## Results

Trained on 24/25 data, tested on 1/1/20 to 30/11/20 (Tests use recorded weather, so are better than the live forecast)

| Forecast | RMSE |
|---|---|
| Baseline | 2,755 MW |
| Random Forest | 1,730 MW |
| Ridge | 1,309 MW |
| Ridge + boosting on Ridge's errors | 1,246 MW |
| **Ridge + boosting, with school holidays (live model)** | **1,227 MW** |
| NESO official day-ahead forecast | 886 MW |


## Live forecast

A GitHub Actions job [`daily-forcaster.yml`](.github/workflows/daily-forcaster.yml) runs every evening:

- Scores the last complete day's forecasts (mine, NESO's and the baseline) against what happened
- Forecasts tomorrow and saves NESO's latest forecast next to it
- Publishes the [results page](https://onafuwadav.github.io/uk-electricity-demand-forecast/) which is rebuilt again around midday to show demand so far
- On the first run of each month, trains a new model on the latest 2 years and keeps it only if it is more accurate on the last 28 unseen days

The model version comes from the latest git tag (`vX.Y`). Each tag starts a fresh model at `vX.Y.0`, and accepted monthly retrains count up from there. Everything the job records is in [`live/`](live/)

## Contact

David Onafuwa: [LinkedIn](https://www.linkedin.com/in/david-onafuwa) · [Donafuwa@outlook.com](mailto:Donafuwa@outlook.com)

## Acknowledgements

- Demand outturn and NESO day-ahead demand forecasts from the Elexon BMRS Insights API, used under the [BMRS Data Licence](https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/)
- Weather from [Open-Meteo](https://open-meteo.com/) (CC BY 4.0)
- Bank holidays from [GOV.UK](https://www.gov.uk/bank-holidays)


<!-- Tech stack badges -->
[python-badge]: https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[sklearn-badge]: https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white
[sklearn-url]: https://scikit-learn.org/
[pandas-badge]: https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white
[pandas-url]: https://pandas.pydata.org/
[numpy-badge]: https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white
[numpy-url]: https://numpy.org/
