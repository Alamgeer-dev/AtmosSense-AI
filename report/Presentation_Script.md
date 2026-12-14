# AtmosSense AI — Presentation Script (5–7 Minutes)

**Project:** AtmosSense AI — Intelligent Weather Forecasting Using RNN and LSTM  
**Course:** Deep Learning 6A & 6B — Assignment 3 (Project Part B: RNN and LSTM)  
**Presenter:** [Your Name]

> **Note:** Before presenting, fill in the actual results from `results/model_comparison.csv` or `models/model_metadata.json` (MAE/RMSE/MSE/training time). Do not guess the numbers.

---

## 0:00 – 0:45 | Introduction
"Hello everyone. My name is [Your Name], and today I am presenting my Deep Learning project called **AtmosSense AI**.

AtmosSense AI is an intelligent weather forecasting system that uses two deep learning models — a **Basic Recurrent Neural Network (RNN)** and a **Long Short-Term Memory (LSTM)** — to predict the next hour's temperature based on past weather observations.

This project was developed for **Deep Learning Assignment 3, Part B: RNN and LSTM**."

---

## 0:45 – 1:30 | Problem Statement & Objective
"Weather changes over time, and temperature depends strongly on recent conditions like pressure, humidity, and wind. The problem I wanted to solve is: **can we predict the next hour's temperature using the previous 24 hours of weather data?**

The main objective was to build and train two different deep learning models — a Basic RNN and an LSTM — using the **same dataset and the same experimental setup**, then compare their performance fairly and see which one performs better."

---

## 1:30 – 2:30 | Dataset Explanation
"For this project, I **self-collected** an hourly weather dataset for Lahore, Pakistan using the **Open-Meteo Historical Archive API** (free, no API key). I collected 4 years of data (2021-01-01 to 2024-12-31), which gave 35,064 hourly observations, and saved it as a clean CSV with a metadata JSON.

I documented the collection in `src/collect_data.py`. Then I prepared the data: parsed timestamps, sorted chronologically, handled missing/sentinel values, resampled/normalized to hourly, and created sequences so the model input is easy to understand: **24 hourly observations predict the next hour temperature**.

I selected five features:
- Temperature
- Atmospheric pressure
- Relative humidity
- Wind speed
- Maximum wind speed

I also handled missing values, replaced invalid sentinel values, normalized the data using MinMaxScaler, and created sequences. Importantly, I fit the scaler on the training data only to avoid data leakage. I split the data chronologically into training, validation, and test sets."

---

## 2:30 – 3:15 | RNN Architecture
"The first model is a **Basic RNN**.

An RNN processes data step by step and keeps a hidden state, which works like short-term memory. In my model, the input shape is 24 time steps by 5 features. I used a SimpleRNN layer with 64 units and tanh activation, a dropout layer to reduce overfitting, and a dense output layer to predict one temperature value.

I trained it using the Adam optimizer, mean squared error loss, early stopping, and the same settings used for the LSTM so the comparison would be fair."

---

## 3:15 – 4:00 | LSTM Architecture
"The second model is an **LSTM**, which stands for Long Short-Term Memory.

LSTM is an improved type of RNN. It uses gates to decide what information to keep, what to forget, and what to output. This helps it learn time patterns more effectively.

The LSTM model uses the same input and almost the same structure: an LSTM layer with 64 units, dropout, and a dense output layer. I used the same training settings as the RNN to keep the experiment fair."

---

## 4:00 – 4:45 | Training Demonstration
"Now I’ll briefly show the training process.

In the notebook, I load the dataset, preprocess it, create the 24-hour sequences, and train both models. I used early stopping so the model stops when validation loss stops improving. I also measured training time.

After training, I saved the models, the scaler, and the evaluation results so they can be used in the web application."

*(Show the notebook training cells / training output.)*

---

## 4:45 – 5:30 | Model Comparison & Results
"After training, I evaluated both models on the same unseen test set. I converted predictions back to degrees Celsius before calculating the metrics.

Here are the actual results from my experiment:
- **RNN MAE:** [RNN MAE] °C
- **LSTM MAE:** [LSTM MAE] °C
- **RNN RMSE:** [RNN RMSE] °C
- **LSTM RMSE:** [LSTM RMSE] °C
- **RNN MSE:** [RNN MSE] °C²
- **LSTM MSE:** [LSTM MSE] °C²
- **RNN Training Time:** [RNN time] seconds
- **LSTM Training Time:** [LSTM time] seconds

Based on these measured results, **[RNN/LSTM] performed better** on this test set because it achieved the lower error. I also displayed graphs for training loss, actual vs predicted temperature, and error comparison."

*(Show the comparison table and plots.)*

---

## 5:30 – 6:30 | Live Website Demonstration
"I also built a web application called **AtmosSense AI** using Streamlit.

The dashboard has a professional weather theme and includes:
- a home page with project details and actual results,
- a prediction page where I can upload a CSV file with 24 hourly weather observations,
- a model comparison page with charts and metrics,
- and pages explaining the models and project details.

Now I’ll upload a sample CSV and generate a prediction. The app loads the real trained RNN and LSTM models and shows the next-hour temperature prediction in Celsius."

*(Demo: open app, upload CSV, click Predict, show comparison page.)*

---

## 6:30 – 7:00 | Conclusion
"In conclusion, AtmosSense AI successfully trained and compared a Basic RNN and an LSTM on the same weather time-series dataset. The project shows how deep learning can be used for sequence-based weather forecasting.

The key takeaway is that using the same data, preprocessing, and evaluation setup makes the comparison fair and meaningful. Based on the actual results, **[RNN/LSTM] gave better performance** in this experiment.

Thank you for listening. I’m happy to answer any questions."

---

## Quick Q&A Prep
- **Why hourly resampling?** The dataset is recorded every 10 minutes; resampling to hourly makes the “24 hours → next hour” task clear and reduces noise.
- **How did you prevent data leakage?** I split chronologically and fit the MinMaxScaler only on training data.
- **Why LSTM can perform better?** It uses gates to control memory, which helps with vanishing gradient issues in basic RNNs.
- **Why not claim LSTM is always better?** Because the conclusion must come from actual measured test results on this experiment.