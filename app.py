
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


def simulation_mode():
    numeric, categorical = get_user_data()

    original_usage = numeric[1]
    original_score = predict_score(numeric, categorical)

    print("\n===== SNS Usage Simulation =====")
    print(f"Current predicted score: {original_score:.2f}")

    try:
        new_usage = float(
            input("Enter your new daily SNS usage hours: ")
        )

        if new_usage < 0:
            print("Usage hours cannot be negative.")
            return

        numeric[1] = new_usage
        new_score = predict_score(numeric, categorical)

        print(f"\nOriginal usage: {original_usage:.1f} hours")
        print(f"New usage: {new_usage:.1f} hours")
        print(f"Original score: {original_score:.2f}")
        print(f"New predicted score: {new_score:.2f}")
        print(f"Predicted change: {new_score - original_score:+.2f}")

    except ValueError:
        print("Please enter a valid number.")


def main():
    while True:
        print("\n================================")
        print("          JOMO COACH")
        print("================================")
        print("1. Predict Mental Health Score")
        print("2. Simulate SNS Usage Reduction")
        print("3. Exit")

        choice = input("\nSelect a feature (1-3): ")

        if choice == "1":
            predict_mode()
        elif choice == "2":
            simulation_mode()
        elif choice == "3":
            print("Thank you for using JOMO Coach!")
            break
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()
