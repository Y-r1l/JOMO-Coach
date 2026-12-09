
import joblib
import numpy as np

# Load trained model
package = joblib.load("models/best_model.pkl")

model = package["model"]
scaler = package["scaler"]
encoder = package["encoder"]


def predict_score(numeric_values, categorical_values):
    numeric_array = np.array([numeric_values], dtype=float)

    scaled_numeric = scaler.transform(numeric_array)
    encoded_categorical = encoder.transform([categorical_values])

    processed_data = np.hstack(
        [scaled_numeric, encoded_categorical]
    )

    prediction = model.predict(processed_data)[0]

    return float(np.clip(prediction, 0, 10))


def get_user_data():
    print("\n===== Enter Your Information =====")

    age = float(input("Age: "))
    usage = float(input("Daily social media usage hours: "))
    sleep = float(input("Sleep hours per night: "))
    conflicts = float(input("Conflicts over social media: "))
    addiction = float(input("Addiction score (1-10): "))

    gender = input("Gender (Male/Female): ")
    academic = input(
        "Academic level (Undergraduate/Graduate/High School): "
    )
    platform = input("Most used platform: ")
    academic_impact = input(
        "Does social media affect academic performance? (Yes/No): "
    )
    relationship = input(
        "Relationship status (Single/In Relationship/Complicated): "
    )

    numeric_values = [
        age, usage, sleep, conflicts, addiction
    ]

    categorical_values = [
        gender, academic, platform,
        academic_impact, relationship
    ]

    return numeric_values, categorical_values


def predict_mode():
    numeric, categorical = get_user_data()

    score = predict_score(numeric, categorical)

    print("\n===== Prediction Result =====")
    print(f"Predicted Mental Health Score: {score:.2f}/10")


def main():
    while True:
        print("\n================================")
        print("          JOMO COACH")
        print("================================")
        print("1. Predict Mental Health Score")
        print("2. Exit")

        choice = input("\nSelect a feature (1-2): ")

        if choice == "1":
            predict_mode()
        elif choice == "2":
            print("Thank you for using JOMO Coach!")
            break
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()
