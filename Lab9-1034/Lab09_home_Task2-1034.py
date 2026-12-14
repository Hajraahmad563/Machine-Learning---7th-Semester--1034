import time
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split, ParameterGrid, ParameterSampler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, ConfusionMatrixDisplay

df = pd.read_csv("train.csv")
X = df.drop("price_range", axis=1)
y = df["price_range"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

def create_model(settings):
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(settings["neurons"], activation=settings["activation"]),
        layers.Dense(4, activation="softmax")
    ])
    model.compile(
        optimizer=settings["optimizer"],
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

search_space = {
    "optimizer": ["adam", "sgd"],
    "activation": ["relu", "tanh"],
    "neurons": [16, 64],
    "epochs": [10, 30]
}

grid_settings = list(ParameterGrid(search_space))
random_settings = list(ParameterSampler(search_space, n_iter=5, random_state=42))

def run_search(settings_list, search_name):
    best_accuracy = 0
    best_settings = None
    best_model = None
    start = time.time()

    for settings in settings_list:
        tf.keras.utils.set_random_seed(42)
        model = create_model(settings)
        model.fit(X_train, y_train, epochs=settings["epochs"],
                  batch_size=32, verbose=0)
        predictions = np.argmax(model.predict(X_test, verbose=0), axis=1)
        accuracy = accuracy_score(y_test, predictions)

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_settings = settings
            best_model = model

    elapsed = time.time() - start
    print(search_name)
    print("Models trained:", len(settings_list))
    print("Best accuracy:", round(best_accuracy, 4))
    print("Best settings:", best_settings)
    print("Time:", round(elapsed, 2), "seconds")
    return best_model, best_settings, best_accuracy, elapsed

grid_model, grid_best, grid_accuracy, grid_time = run_search(grid_settings, "GRID SEARCH")
random_model, random_best, random_accuracy, random_time = run_search(random_settings, "RANDOM SEARCH")

comparison = pd.DataFrame([
    ["Grid Search", grid_accuracy, grid_time, grid_best],
    ["Random Search", random_accuracy, random_time, random_best]
], columns=["Method", "Best Accuracy", "Time", "Best Settings"])
print(comparison.to_string(index=False))

best_settings = grid_best if grid_accuracy >= random_accuracy else random_best
tf.keras.utils.set_random_seed(42)
final_model = create_model(best_settings)
final_model.fit(X_train, y_train, epochs=best_settings["epochs"], batch_size=32, verbose=0)

y_pred = np.argmax(final_model.predict(X_test, verbose=0), axis=1)
print("Final accuracy:", round(accuracy_score(y_test, y_pred), 4))
print(classification_report(y_test, y_pred))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot()
plt.show()
