# 📈 AI-Driven Real-Time Stock Predictor

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn-F7931E.svg)](https://scikit-learn.org/)
[![Data Source](https://img.shields.io/badge/Data-Yahoo%20Finance-7B0099.svg)](https://finance.yahoo.com/)

An end-to-end Machine Learning web dashboard designed to forecast short-term market trends for Indian equities (NSE). By extracting streaming market data, computing fundamental momentum indicators, reducing mathematical noise with **Principal Component Analysis (PCA)**, and running classifications through a **Random Forest** engine, this application outputs actionable **BUY**, **SELL**, or **HOLD** insights via an elegant dual-column comparison dashboard.

---

## 🚀 Key Features

* **Real-Time Data Streaming:** Seamless automated pipeline integrated with the Yahoo Finance API to capture live daily OHLCV candlestick variables.
* **Algorithmic Technical Indicator Engine:** Dynamically calculates mathematical market metrics:
  * **Simple Moving Averages (SMA):** 10-day and 50-day window metrics to capture baseline velocity.
  * **Relative Strength Index (RSI):** 14-day tracking to isolate overbought or oversold asset states.
  * **MACD & MACD Signal:** Moving Average Convergence Divergence tracking to intercept shifting momentum.
* **Dimensionality Reduction (PCA):** Leverages Principal Component Analysis to explain over 95% of asset variance while removing collinearity and noise across features.
* **Imbalance-Resilient Machine Learning:** Implements a tuned Random Forest Classifier utilizing balanced class weights to optimize precision/recall under true market distributions.
* **Side-by-Side Asset Dashboard:** Interactive Streamlit layout allowing users to compare cross-ticker signals and view responsive chronological price tracking charts.

---

## 🛠️ System & Mathematical Architecture

### 1. Data Collection & Preprocessing
Raw structural market records (Open, High, Low, Close, Volume) are ingested sequentially. Features are transformed into statistical representations of market state via custom rolling window vector operations:

$$
\text{RSI} = 100 - \left( \frac{100}{1 + \frac{\text{EMA(U, 14)}}{\text{EMA(D, 14)}}} \right)
$$

### 2. Dimensionality Reduction (PCA)
To guard against the curse of dimensionality and structural overfitting, standard scaling is enforced followed by an orthogonal transformation:

$$
X_{\text{scaled}} \xrightarrow{\text{PCA}} X_{\text{principal-components}}
$$

### 3. Classification Engine
The operational predictions map asset returns into localized classifications over a look-ahead horizon ($t + 5$ days) based on an alpha threshold ($\alpha = 2\%$):

$$
\begin{aligned}
\text{Signal} = \begin{cases} 
      1 & \text{if } \Delta\% \text{ Price} > +2\% \quad \text{(BUY)} \\
     -1 & \text{if } \Delta\% \text{ Price} < -2\% \quad \text{(SELL)} \\
      0 & \text{otherwise} \quad \quad \quad \text{(HOLD)}
   \end{cases}
\end{aligned}
$$

---

## 📁 Repository Structure

```text
├── 1.ipynb                 # Experimental notebook (EDA, Feature Engineering, PCA, Training)
├── app.py                  # Production Streamlit Dashboard source code
├── reliance_rf_model.pkl   # Serialized Trained Random Forest Classifier
├── reliance_pca.pkl        # Serialized Principal Component Analysis Transformer
├── reliance_scaler.pkl     # Serialized StandardScaler Instance
└── README.md               # Documentation
