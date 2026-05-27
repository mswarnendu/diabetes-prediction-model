import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def train(epochs, lr, features, outputs):
    """
    Trains the model and gets finalized weights and bias

    Args:
        - epochs: amount of epochs the model trains over
        - lr: learning rate of the model
        - features: feature data for the model used in training (age, glucose, etc.)
        - outputs: actual values the model compares with in training

    Returns:
        - w: finalized weights for every feature
        - b: finalized bias for the model
    """

    n_features = len(features[0])
    w = np.zeros(n_features)
    b = 0

    losses = []

    for _ in range(1, epochs + 1):

        z = features @ w + b

        pred = 1/(1 + np.exp(-z))

        gradient_w = (1/len(outputs)) * (features.T @ (pred - outputs))
        gradient_b = (1/len(outputs)) * np.sum(pred - outputs)

        w = w - lr * gradient_w
        b = b - lr * gradient_b

    return w, b


def test(w, b, features, outcomes):
    """
    Tests the model with weights per feature, bias, and testing batches of outcomes and features

    Args:
        - w: weights used in testing
        - b: bias used in testing
        - features: feature data used for testing
        - outcomes: actual outcomes needed for testing the model

    Prints validation accuracy
    """

    z = features @ w + b

    pred = 1/(1 + np.exp(-z))

    pred_class = (pred >= 0.7).astype(int)

    accuracy = np.mean(pred_class == outcomes)

    print(f"Validation Accuracy: {(accuracy * 100):.2f}%")


def predict(w, b, features):
    """
    Predicts whether the profile has diabetes by returning a 0 (no diabetes) or 1 (has diabetes).
    """

    z = features @ w + b

    pred = 1/(1 + np.exp(-z))

    return (pred >= 0.7).astype(int)


def prompt():
    """
    Asks the user for their profile.
    """

    print("Enter patient data:\n")

    pregnancies = float(input("Number of pregnancies: "))
    glucose = float(input("Glucose (mg/dL): "))
    blood_pressure = float(input("Blood Pressure (mmHg): "))
    skin_thickness = float(input("Skin Thickness (mm): "))
    insulin = float(input("Insulin (in µU/mL): "))
    bmi = float(input("BMI (kg/m²): "))
    diabetes_pedigree_function = float(
        input("Diabetes Pedigree Function (0-2 typically): "))
    age = float(input("Age: "))

    return np.array([
        pregnancies, glucose, blood_pressure, skin_thickness,
        insulin, bmi, diabetes_pedigree_function, age])


def main():

    df = pd.read_csv("data/diabetes.csv")

    EPOCHS = 1000
    LR = 3e-4

    X = df.drop("Outcome", axis=1).fillna(0).values
    Y = df["Outcome"].values

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42)

    weights, bias = train(EPOCHS, LR, X_train, Y_train)

    test(weights, bias, X_test, Y_test)

    profile = prompt()

    prediction = predict(weights, bias, profile)

    print()

    if prediction == 1:
        print("You likely have diabetes.")
    else:
        print("You likely don't have diabetes.")


if __name__ == "__main__":
    main()
