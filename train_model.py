
import csv
import os
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.linear_model import LinearRegression, Ridge

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


# =====================================
# 1. Load Dataset
# =====================================

DATA_PATH = "data/students_social_media_addiction.csv"

with open(DATA_PATH, "r", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)
    data = list(reader)

print("Dataset loaded successfully!")
print("Original rows:", len(data))


# =====================================
# 2. Define Features and Target
# =====================================

TARGET = "Mental_Health_Score"

NUMERIC_FEATURES = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Sleep_Hours_Per_Night",
    "Conflicts_Over_Social_Media",
    "Addicted_Score"
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Academic_Level",
    "Most_Used_Platform",
    "Affects_Academic_Performance",
    "Relationship_Status"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# =====================================
# 3. Clean Dataset
# =====================================

valid_data = []

for row in data:
    try:
        if any(
            row[key] is None or row[key].strip() == ""
            for key in FEATURES + [TARGET]
        ):
            continue

        for key in NUMERIC_FEATURES + [TARGET]:
            float(row[key])

        valid_data.append(row)

    except (ValueError, TypeError):
        continue

print("Valid rows:", len(valid_data))
print("Removed rows:", len(data) - len(valid_data))


# =====================================
# 4. Prepare Raw Features
# =====================================

X = [
    [
        float(row[key]) if key in NUMERIC_FEATURES else row[key]
        for key in FEATURES
    ]
    for row in valid_data
]

y = np.array([
    float(row[TARGET])
    for row in valid_data
])


# =====================================
# 5. Split Dataset
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# =====================================
# 6. Separate Numeric and Categorical Data
# =====================================

numeric_count = len(NUMERIC_FEATURES)

X_train_num = np.array(
    [row[:numeric_count] for row in X_train],
    dtype=float
)

X_test_num = np.array(
    [row[:numeric_count] for row in X_test],
    dtype=float
)

X_train_cat = [
    row[numeric_count:] for row in X_train
]

X_test_cat = [
    row[numeric_count:] for row in X_test
]


# =====================================
# 7. Preprocessing
# =====================================

scaler = StandardScaler()

X_train_num_scaled = scaler.fit_transform(X_train_num)
X_test_num_scaled = scaler.transform(X_test_num)

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

X_train_cat_encoded = encoder.fit_transform(X_train_cat)
X_test_cat_encoded = encoder.transform(X_test_cat)

X_train_processed = np.hstack([
    X_train_num_scaled,
    X_train_cat_encoded
])

X_test_processed = np.hstack([
    X_test_num_scaled,
    X_test_cat_encoded
])

print("\nPreprocessing completed!")


# =====================================
# 8. Define Regression Models
# =====================================

models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    )
}


# =====================================
# 9. Train and Evaluate Models
# =====================================

best_model = None
best_score = float("-inf")
best_name = ""

print("\n===== MODEL EVALUATION =====")

for name, model in models.items():

    model.fit(X_train_processed, y_train)

    predictions = model.predict(X_test_processed)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5

    print("\nModel:", name)
    print("R2 Score:", round(r2, 4))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))

    if r2 > best_score:
        best_score = r2
        best_model = model
        best_name = name


# =====================================
# 10. Save Best Model and Preprocessing
# =====================================

os.makedirs("models", exist_ok=True)

model_package = {
    "model": best_model,
    "scaler": scaler,
    "encoder": encoder,
    "numeric_features": NUMERIC_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "features": FEATURES,
    "model_name": best_name
}

joblib.dump(
    model_package,
    "models/best_model.pkl"
)

print("\n===== BEST MODEL =====")
print("Best Model:", best_name)
print("Best R2 Score:", round(best_score, 4))
print("Model saved successfully!")
