# AtmosSense AI — Intelligent Weather Forecasting Using RNN & LSTM

**AtmosSense AI** is a Deep Learning project that compares a **Basic Recurrent Neural Network (RNN)** and a **Long Short-Term Memory (LSTM)** model for next-hour temperature forecasting using the **Jena Climate Dataset**.

This repository was prepared for:

- **Course:** Deep Learning 6A & 6B — Assignment 3
- **Project Part (B):** RNN and LSTM (5 Marks)

## Project Goal

Build and train two different deep learning models (SimpleRNN and LSTM) on the **same** weather time-series dataset, evaluate them using the **same** metrics, and compare their real performance.

**Forecasting task:** use the previous **24 hourly weather observations** to predict the **next hour's temperature (°C)**.

## Key Features

- End-to-end preprocessing pipeline (cleaning, resampling, scaling, sequence generation)
- Chronological train/validation/test split (no shuffling / no leakage)
- Scaler fit on training data only
- Two trained-from-scratch models: **Basic RNN** and **LSTM**
- Actual evaluation metrics: **MAE, MSE, RMSE** (in °C)
- Training time measurement and inference timing
- Comparison plots and CSV results
- Streamlit web app that loads the **actual trained models** for live predictions
- Colab notebook with full step-by-step workflow

## Dataset

**Jena Climate Dataset** (Max Planck Institute for Biogeochemistry)  
Primary source (assignment): https://storage.googleapis.com/download.tensorflow.org/data/jena_climate_2009_2016.csv.zip  
Working mirror used by the training script (for reliability): https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip

- Time period: 2009–2016
- Original frequency: 10-minute observations
- Resampled in this project to: **hourly** (for interpretable 24-hour lookback)
- Features used:
  - `T (degC)` — Temperature (target)
  - `p (mbar)` — Atmospheric pressure
  - `rh (%)` — Relative humidity
  - `wv (m/s)` — Wind speed
  - `max. wv (m/s)` — Maximum wind speed

> The raw dataset is not committed to this repository (it is large). The notebook and training script download it automatically.

## Model Architectures

Both models use comparable settings for a fair comparison.

### Model A — Basic RNN
- `Input(shape=(24, 5))`
- `SimpleRNN(64, activation='tanh')`
- `Dropout(0.1)`
- `Dense(1)` (linear output)

### Model B — LSTM
- `Input(shape=(24, 5))`
- `LSTM(64, activation='tanh')`
- `Dropout(0.1)`
- `Dense(1)` (linear output)

### Training configuration (same for both)
- Optimizer: Adam (`learning_rate=0.001`)
- Loss: MSE
- Metric: MAE (during training)
- Batch size: 64
- Max epochs: 30
- Early stopping: `patience=5`, restore best weights
- Random seed: 42

## Evaluation

Both models are evaluated on the same unseen chronological test set. Predictions are inverse-transformed back to **Celsius** before computing metrics.

Metrics reported:
- **MAE** (Mean Absolute Error, °C)
- **MSE** (Mean Squared Error, °C²)
- **RMSE** (Root Mean Squared Error, °C)
- **Training time** (seconds)
- **Inference time** (ms/sample)

The actual measured results are saved to:
- `results/model_comparison.csv`
- `models/model_metadata.json`
- plots in `results/`

## Project Structure

```text
AtmosSense-AI/
│
├── app.py                         # Streamlit web application
├── requirements.txt               # Python dependencies
├── README.md
├── .gitignore
│
├── notebooks/
│   └── AtmosSense_AI_RNN_LSTM.ipynb
│
├── src/
│   ├── config.py                  # Shared experiment configuration
│   ├── data_utils.py              # Download/clean/resample/sequence utilities
│   ├── model_utils.py             # RNN/LSTM builders
│   ├── train.py                   # End-to-end training + evaluation script
│   └── build_notebook.py          # Rebuilds the notebook programmatically
│
├── models/
│   ├── rnn_model.keras            # Trained RNN (generated after training)
│   ├── lstm_model.keras           # Trained LSTM (generated after training)
│   ├── scaler.pkl                 # Fitted MinMaxScaler (generated after training)
│   └── model_metadata.json        # Actual metrics/config (generated after training)
│
├── data/
│   └── README.md                  # Dataset instructions (raw data not committed)
│
├── results/
│   ├── model_comparison.csv       # Actual measured comparison (generated)
│   ├── training_loss.png          # Generated plot
│   ├── prediction_comparison.png  # Generated plot
│   ├── performance_comparison.png # Generated plot
│   └── error_distribution.png     # Generated plot
│
└── report/
    ├── generate_report.py         # Builds the PDF report from actual results
    └── AtmosSense_AI_Report.pdf   # Generated report
```

## Setup (Local)

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/AtmosSense-AI.git
cd AtmosSense-AI
```

### 2. Create and activate a virtual environment (recommended)
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

## Train the Models (Generates Real Artifacts)

Run the training pipeline to download the dataset, preprocess it, train both models, evaluate them, and save all artifacts:

```bash
python -m src.train
```

This will produce:
- `models/rnn_model.keras`
- `models/lstm_model.keras`
- `models/scaler.pkl`
- `models/model_metadata.json`
- `results/model_comparison.csv`
- plots in `results/`

> Note: Training time depends on your machine (CPU/GPU). The project works on CPU.

## Run the Web App (Local)

### Option A — Vercel-compatible FastAPI app (recommended if deploying to Vercel)
This repo now includes a FastAPI `app.py` that exposes a top-level `app` (required by Vercel).

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Then open `http://127.0.0.1:8000`.

### Option B — Streamlit app (original dashboard)
The original Streamlit UI is preserved as `streamlit_app.py`.

```bash
streamlit run streamlit_app.py
```

Both options load the actual trained RNN/LSTM models from `models/` and use the real metrics from `models/model_metadata.json`.

### CSV input format for prediction
The uploaded CSV must contain these columns (same names as the dataset):
- `T (degC)`
- `p (mbar)`
- `rh (%)`
- `wv (m/s)`
- `max. wv (m/s)`

Provide at least **24 hourly rows**. An optional `Date Time` column is supported for chronological sorting.

## Run the Notebook

Open the notebook in Jupyter or Google Colab:

- `notebooks/AtmosSense_AI_RNN_LSTM.ipynb`

The notebook includes dataset download, preprocessing, model training, evaluation, plots, and artifact saving.

## Generate the PDF Report

After training (so real metrics are available):

```bash
python report/generate_report.py
```

This creates/updates:
- `report/AtmosSense_AI_Report.pdf`

The report includes editable placeholders for student/course details.

## Deployment

### Vercel (requested)
This project includes Vercel-compatible files:
- `app.py` (FastAPI app with top-level `app`)
- `api/index.py` (serverless entrypoint)
- `vercel.json`

**Steps:**
1. Push this repo to GitHub.
2. In Vercel, **Add New Project** and import the repo.
3. Framework preset can be **Other** (Vercel will detect Python via config).
4. Deploy.

**Important:** make sure the trained model artifacts are included in the deployment (`models/rnn_model.keras`, `models/lstm_model.keras`, `models/scaler.pkl`, `models/model_metadata.json`). Without them, the site will load but prediction will return an artifact-missing error.

> Note: TensorFlow model loading can be heavy on serverless cold starts. If Vercel build/runtime limits are hit, use Streamlit Community Cloud for the Streamlit version (`streamlit_app.py`) or deploy the FastAPI app on a container-friendly host.

### Streamlit Community Cloud (alternative)
- Main file: `streamlit_app.py`
- Also requires the `models/` artifacts and `requirements.txt`

## Screenshots

Add screenshots after running the app (recommended):
- `results/app_home.png`
- `results/app_prediction.png`
- `results/app_comparison.png`

Example markdown:
```md
![Home Dashboard](results/app_home.png)
![Prediction Page](results/app_prediction.png)
![Model Comparison](results/app_comparison.png)
```

## Academic Integrity / Experiment Integrity

- No pretrained models are used.
- No fabricated metrics are hardcoded.
- The web app loads real trained models and real measured metadata.
- RNN and LSTM are trained and evaluated under the same experimental conditions.

## Limitations

- Forecast horizon is only 1 hour ahead.
- Uses a small feature set (5 variables).
- Single-location dataset (Jena, Germany) may not generalize to all climates.
- No probabilistic/uncertainty forecast (point prediction only).

## References

- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*.
- Chollet, F. et al. Keras Documentation. https://keras.io/
- TensorFlow Time Series Tutorial / Jena Climate Dataset. https://www.tensorflow.org/tutorials/structured_data/time_series
- Max Planck Institute for Biogeochemistry — Jena Climate Dataset.

## Author / Submission Placeholders

- **Student Name:** [Your Name]
- **Registration Number:** [Your Registration Number]
- **Instructor:** [Instructor Name]
- **University:** [University Name]
- **Submission Date:** [Date]
