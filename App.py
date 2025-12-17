import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path

# --------------------------------------------------------
# 1. Define the same SimpleANN class (needed for unpickling)
# --------------------------------------------------------
class SimpleANN:
    def __init__(self, input_dim, hidden_dim=16, lr=0.01):
        self.lr = lr
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        rng = np.random.default_rng(42)
        self.W1 = rng.normal(0, 0.1, size=(input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = rng.normal(0, 0.1, size=(hidden_dim, 1))
        self.b2 = np.zeros((1, 1))

    @staticmethod
    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def relu(z):
        return np.maximum(0, z)

    @staticmethod
    def relu_grad(z):
        return (z > 0).astype(np.float32)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = self.relu(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = self.sigmoid(z2)
        cache = (X, z1, a1, z2, a2)
        return a2, cache

    @staticmethod
    def mse_loss(y_pred, y_true):
        return np.mean((y_pred - y_true) ** 2)

    def backward(self, cache, y_true, y_pred):
        # Not used in Streamlit (no training), but kept for compatibility
        X, z1, a1, z2, a2 = cache

    def predict_proba(self, X):
        y_hat, _ = self.forward(X)
        return y_hat

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba >= 0.5).astype(np.float32)

    @staticmethod
    def accuracy(y_true, y_pred):
        return np.mean(y_true == y_pred)


# --------------------------------------------------------
# 2. Load model and dataset schema
# --------------------------------------------------------
@st.cache_resource
def load_model_and_data():
    # load ANN pickle
    pkl_path = Path("gender_ann.pkl")
    if not pkl_path.exists():
        st.error("gender_ann.pkl not found. Put it in the same folder as app.py.")
        st.stop()

    with open(pkl_path, "rb") as f:
        model = pickle.load(f)

    # load CSV to know feature names and ranges
    csv_path = Path("gender_classification_v7.csv")
    if not csv_path.exists():
        st.error("gender_classification_v7.csv not found in the app folder.")
        st.stop()

    df = pd.read_csv(csv_path)
    feature_cols = df.columns.drop("gender").tolist()

    return model, df, feature_cols


model, df, feature_cols = load_model_and_data()

# --------------------------------------------------------
# 3. Streamlit UI
# --------------------------------------------------------
st.title("Gender Classification with ANN (from scratch)")

st.markdown(
    """
This app uses a simple **Artificial Neural Network (ANN)** trained from scratch
(using NumPy, SGD, and mean squared error) to classify gender based on facial
features.
"""
)

st.subheader("Enter feature values")

user_vals = {}

for col in feature_cols:
    col_min = float(df[col].min())
    col_max = float(df[col].max())
    default = float(df[col].median())

    # Small step for continuous features
    step = 0.1 if col_max - col_min < 10 else 1.0

    user_vals[col] = st.number_input(
        label=col,
        min_value=col_min,
        max_value=col_max,
        value=default,
        step=step,
    )

# Convert to model input
X_new = np.array([[user_vals[col] for col in feature_cols]], dtype=np.float32)

if st.button("Predict Gender"):
    y_pred = model.predict(X_new)[0, 0]  # 0 or 1
    gender_label = "Female" if y_pred == 1.0 else "Male"

    st.success(f"Predicted gender: **{gender_label}**")