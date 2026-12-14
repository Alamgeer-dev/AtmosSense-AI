# LinkedIn Project Post (Draft)

Excited to share my Deep Learning project: **AtmosSense AI - Weather Forecasting with RNN & LSTM**.

This was built for **Deep Learning (6A & 6B) - Assignment 3 (RNN and LSTM)**.

**What I built**
- Collected my own hourly weather dataset for Lahore (2021-2024) using the Open-Meteo Historical Archive API (`src/collect_data.py`) and documented the full collection/prep pipeline.
- Trained two sequence models from scratch on the **same chronological split**:
  - Basic RNN
  - LSTM
- Compared them on the same held-out test set using MAE/MSE/RMSE (°C).
- Built a working Vercel demo that loads the trained weights and shows next-hour temperature predictions.

**Task:** use the previous 24 hours of weather data (temperature, pressure, humidity, wind speed, gust) to predict the next hour's temperature.

**Results (test set):**
- Basic RNN: MAE 0.564 °C, RMSE 0.818 °C
- LSTM: MAE 0.576 °C, RMSE 0.827 °C

The comparison showed how much preprocessing, fair splits, and evaluation design matter in time-series ML.

GitHub: [add your GitHub repo link]
Live Demo: https://atmosai-one.vercel.app/
Instructor: [tag instructor]

#DeepLearning #RNN #LSTM #TimeSeries #MachineLearning #Python #TensorFlow #FastAPI #Vercel #AI #StudentProject
