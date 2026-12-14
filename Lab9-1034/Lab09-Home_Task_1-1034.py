import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("diabetes.csv")
print("Shape:", df.shape)
print("Class counts:")
print(df["Outcome"].value_counts())

zero_columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for column in zero_columns:
    df[column] = df[column].replace(0, np.nan)
    df[column] = df[column].fillna(df[column].median())

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

def build_model(activation):
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(16, activation=activation),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam",
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model

activations = ["relu", "tanh", "sigmoid", "leaky_relu"]
average_accuracies = {}

for activation in activations:
    scores = []
    for seed in [42, 43, 44]:
        tf.keras.utils.set_random_seed(seed)
        model = build_model(activation)
        model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)
        scores.append(model.evaluate(X_test, y_test, verbose=0)[1])
    average_accuracies[activation] = np.mean(scores)
    print(activation, "average accuracy:", round(average_accuracies[activation], 4))

plt.bar(average_accuracies.keys(), average_accuracies.values())
plt.xlabel("Activation Function")
plt.ylabel("Average Accuracy")
plt.title("Diabetes: Activation Function Comparison")
plt.ylim(0, 1)
plt.show()

best_activation = max(average_accuracies, key=average_accuracies.get)
print("Best activation:", best_activation)
