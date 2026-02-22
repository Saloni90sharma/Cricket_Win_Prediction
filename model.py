"""
model.py
Creates a synthetic dataset for cricket chase situations, trains a
Logistic Regression model, prints training accuracy, and saves the
trained model to model.pkl.

Run: python model.py
This will create `model.pkl` in the same folder.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle


def generate_synthetic_data(n_samples=5000, random_state=42):
    """Generate a synthetic dataset with features:
    - target_runs
    - current_score
    - overs_completed
    - wickets_lost
    And binary label: 1 = Win, 0 = Lose
    """
    rng = np.random.RandomState(random_state)

    # target between 50 and 350
    target_runs = rng.randint(50, 351, size=n_samples)

    # overs_completed between 0 and 49.5 (float, ball precision not required)
    overs_completed = rng.uniform(0, 49.0, size=n_samples).round(1)

    # wickets_lost between 0 and 9
    wickets_lost = rng.randint(0, 10, size=n_samples)

    # current_score must be less than target (chasing) but could be near or far
    # ensure non-negative
    max_current = target_runs - 1
    current_score = (max_current * rng.beta(2, 2, size=n_samples)).astype(int)

    # Calculate derived quantities for label generation
    remaining_runs = (target_runs - current_score).clip(min=0)
    remaining_overs = (50 - overs_completed).clip(min=0.1)
    required_rr = remaining_runs / remaining_overs

    # Create a synthetic probability (logit) influenced by required run rate and wickets
    # Higher required run rate and more wickets reduce win chances.
    logit = (
        -0.9 * required_rr  # strong negative effect
        -0.5 * wickets_lost
        +0.03 * current_score
        +0.02 * (50 - overs_completed)  # slightly helps when more overs remain
        +rng.normal(scale=1.0, size=n_samples)  # noise
    )

    # Convert logit to probability via sigmoid
    prob = 1 / (1 + np.exp(-logit))

    # Generate binary labels
    labels = (prob > 0.5).astype(int)

    df = pd.DataFrame({
        "target_runs": target_runs,
        "current_score": current_score,
        "overs_completed": overs_completed,
        "wickets_lost": wickets_lost,
        "label": labels,
    })

    return df


def train_and_save_model(model_path="model.pkl"):
    """Train Logistic Regression on synthetic data and save model to disk."""
    print("Generating synthetic dataset...")
    df = generate_synthetic_data()

    X = df[["target_runs", "current_score", "overs_completed", "wickets_lost"]]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Training accuracy
    y_pred = model.predict(X_train)
    train_acc = accuracy_score(y_train, y_pred)
    print(f"Training accuracy: {train_acc:.4f}")

    # Save model
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    train_and_save_model()
