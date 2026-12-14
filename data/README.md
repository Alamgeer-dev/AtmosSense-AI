# Data Directory

This project uses the **Jena Climate Dataset** (Max Planck Institute for Biogeochemistry), a public weather time-series dataset recorded in Jena, Germany.

- **Source:** https://storage.googleapis.com/download.tensorflow.org/data/jena_climate_2009_2016.csv.zip
- **Original file:** `jena_climate_2009_2016.csv`
- **Records:** ~420,551 observations (10-minute intervals, 2009–2016)
- **Features used in this project:** Temperature (T, °C), Pressure (p, mbar), Relative Humidity (rh, %), Wind Speed (wv, m/s), Maximum Wind Speed (max. wv, m/s)

## Why the raw CSV is not committed
The raw dataset is large (~42 MB CSV / ~13 MB zipped). To keep the repository lightweight, it is excluded via `.gitignore`.

## How to get the data
The training notebook and the training script automatically download the dataset when you run them:

- **Notebook:** `notebooks/AtmosSense_AI_RNN_LSTM.ipynb` (downloads into a local working folder)
- **Script:** `python -m src.train` (downloads into `data/raw/`)

You can also download it manually from the URL above and place the extracted CSV at:
```
data/raw/jena_climate_2009_2016.csv
```
