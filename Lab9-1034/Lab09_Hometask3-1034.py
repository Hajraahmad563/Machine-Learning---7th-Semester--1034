import numpy as np
import pandas as pd
import keras_tuner as kt
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay

df = pd.read_csv("heart.csv")
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()
print("Shape after removing duplicates:", df.shape)

target_column = "target"
X = df.drop(target_column, axis=1)
y = df[target_column]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

def build_model(hp):
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(
            hp.Int("neurons", min_value=8, max_value=64, step=8),
            activation=hp.Choice("activation", ["relu", "tanh", "sigmoid"])
        ),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer=hp.Choice("optimizer", ["adam", "sgd"]),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

tuner = kt.Hyperband(
    build_model,
    objective="val_accuracy",
    max_epochs=30,
    factor=3,
    directory="heart_hb_dir",
    project_name="heart_disease",
    overwrite=True
)

tuner.search(X_train, y_train, validation_split=0.2, verbose=0)
best_hp = tuner.get_best_hyperparameters(1)[0]
print("Best settings:", best_hp.values)

tf.keras.utils.set_random_seed(42)
best_model = build_model(best_hp)
best_model.fit(X_train, y_train, epochs=30, batch_size=32, verbose=0)

nn_probabilities = best_model.predict(X_test, verbose=0).ravel()
nn_predictions = (nn_probabilities >= 0.5).astype(int)

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)
rf_probabilities = rf_model.predict_proba(X_test)[:, 1]

def evaluate_model(name, y_true, predictions, probabilities):
    print("\n", name)
    print("Accuracy:", round(accuracy_score(y_true, predictions), 4))
    print("Precision:", round(precision_score(y_true, predictions, zero_division=0), 4))
    print("Recall:", round(recall_score(y_true, predictions, zero_division=0), 4))
    print("F1:", round(f1_score(y_true, predictions, zero_division=0), 4))
    print("ROC-AUC:", round(roc_auc_score(y_true, probabilities), 4))
    ConfusionMatrixDisplay(confusion_matrix(y_true, predictions)).plot()
    plt.title(name + " Confusion Matrix")
    plt.show()

evaluate_model("Neural Network", y_test, nn_predictions, nn_probabilities)
evaluate_model("Random Forest", y_test, rf_predictions, rf_probabilities)
