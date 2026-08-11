# ⚡ Electro-Demand: Deep Learning for Electricity Grid Forecasting

An end-to-end machine learning pipeline dedicated to predicting national electricity demand. By combining robust feature engineering (weather, seasonality, and rolling historical data) with advanced Recurrent Neural Networks (RNNs) built in PyTorch, this model provides critical foresight into energy grid loads across multiple future time horizons.

This repository tracks the evolution from a baseline single-step predictor to a highly optimized multi-step Gated Recurrent Unit (GRU) model capable of capturing complex daily and weekly electricity consumption cycles.

## 🔗 Live Demo

**[electro-demand.vercel.app](https://electro-demand.vercel.app/)**

## Model Evolution Journey 

https://docs.google.com/document/d/1b5y6JmNsDuAX6UwApmOi9ge029ZHgj19OQucRFnrXzI/edit?usp=sharing

## 🚀 Key Features

- **Expert-Tuned GRU Architecture** — The final production model utilizes a Gated Recurrent Unit (GRU) enhanced with a direct MLP head and skip connections, offering superior parameter efficiency compared to standard LSTMs.
- **Multi-Step Forecasting Horizons** — Capable of projecting electricity demand 4 to 6 hours into the future simultaneously, allowing for proactive grid management rather than purely reactive tracking.
- **Robust Feature Engineering** — The dataset is engineered with cyclic time encodings (sine/cosine for hours, days, months), demand lag features, rolling means, and specific weather metrics like heating/cooling degree-hours.
- **Unconstrained Output Logic** — Unlike models predicting pollution (which cannot go below zero), this architecture intentionally avoids terminal ReLU activations, allowing the network to naturally learn the data distribution and loss space without artificial boundaries.

## 🛠️ Journey of the Project

The final architecture wasn't guessed; it was the result of a rigorous, multi-stage experimental process designed to isolate exactly what the data needed.

| Phase | Description | Outcome |
|---|---|---|
| **1. Baseline (1-Hour LSTM)** | Plain stacked LSTM predicting a single hour ahead based on a 72-hour sliding window. | Strong baseline (RMSE ~32.05); validated feature engineering but too short-term for practical grid planning. |
| **2. Multi-Step Upgrade (4-Hour LSTM)** | Architecture re-engineered to predict the next 4 hours simultaneously. | Forced the model to learn longer-term dependencies and momentum. |
| **3. Architectural Swap (4-Hour GRU)** | LSTM swapped for a GRU to optimize training and test capacity limits. | With merged gates and fewer parameters, the GRU achieved comparable or better accuracy with a leaner architecture. |
| **4. Pushing Limits (6-Hour GRU)** | GRU extended to a 6-hour prediction window, validated by the 4-hour results. | Confirmed a well-tuned, slightly simpler architecture paired with rich input features generalizes incredibly well to unseen test data. |

📖 Read the full visual journey and model comparisons here: *Electro-Demand Time-Series Model Journey*

## 📦 How to Run This Project

To train the models or run inferences on your local machine, ensure you have Python installed and follow these steps:

### 1. Environment Setup

Navigate to the root directory of the project and install the required Python packages:

```bash
pip install -r requirements.txt
```

Key dependencies include PyTorch, Pandas, NumPy, scikit-learn, and Matplotlib.

### 2. Data Preparation

Ensure your raw dataset (`continuous dataset.csv`) is placed in the project root. The script handles all missing value interpolation, outlier clipping (IQR), and feature scaling automatically.

### 3. Training the Model

Run the main Python script to initialize the data loaders, build the model, and begin the training loop:

```bash
python train_demand_model.py
```

> **Note:** You can easily toggle the `HORIZON`, `RNN_TYPE` (LSTM/GRU), and `WINDOW` variables in the `CONFIG` section of the script to test different model variations.

### 4. Evaluating Outputs

Upon completion, the script will automatically evaluate the model against the chronological test set, generate actual vs. predicted plot grids (e.g., `expert_tuned_gru_4hr_horizons.png`), and save the trained model weights as a `.pth` file.
