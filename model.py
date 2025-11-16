# model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# =========================
# CONFIG
# =========================

selected_features = [
    'servicesDuration', 'bookingLeadTime', 'totalAppointment',
    'holiday', 'newCustomer', 'location', 'lastBehavior',
    'gender', 'serviceMode', 'serviceType', 'depositType'
]

categorical_cols = ['location', 'lastBehavior', 'gender',
                    'serviceMode', 'serviceType', 'depositType']
bool_cols = ['holiday', 'newCustomer']

MODEL_FILE = "rf_model.pkl"
SCALER_FILE = "scaler.pkl"
ENCODER_FILE = "label_encoders.pkl"


# =========================
# TRAINING + PREPROCESSING
# =========================

def train_and_save():
    df = pd.read_csv("Appointment_Dataset.csv")

    X = df[selected_features]
    y = df['no_show']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Label encoding
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col].astype(str))
        # Handle unseen categories in test by replacing them with first class
        X_test[col] = X_test[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
        X_test[col] = le.transform(X_test[col].astype(str))
        label_encoders[col] = le

    # Convert booleans
    for col in bool_cols:
        X_train[col] = X_train[col].astype(int)
        X_test[col] = X_test[col].astype(int)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Random Forest
    rf_model = RandomForestClassifier(
        random_state=42,
        n_estimators=200,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=2,
        max_features='sqrt',
        bootstrap=True,
        class_weight='balanced',
        n_jobs=-1,
        oob_score=True
    )
    rf_model.fit(X_train_scaled, y_train)

    # Save model, scaler, encoders
    joblib.dump(rf_model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    joblib.dump(label_encoders, ENCODER_FILE)

    print("✅ Model trained and saved successfully!")


# =========================
# PREDICTION FUNCTION
# =========================

def predict_no_show(new_data: dict):
    """
    Predict if an appointment will be a no-show.
    Returns prediction, probabilities, and confidence.
    """
    # Load saved objects
    model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    label_encoders = joblib.load(ENCODER_FILE)

    new_df = pd.DataFrame([new_data])

    # Encode categorical safely
    for col, le in label_encoders.items():
        if col in new_df.columns:
            # Map unseen categories to first class
            new_df[col] = new_df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
            new_df[col] = le.transform(new_df[col].astype(str))

    # Convert booleans
    for col in bool_cols:
        if col in new_df.columns:
            new_df[col] = new_df[col].astype(int)

    # Ensure column order
    X_new = new_df[selected_features]

    # Scale
    X_new_scaled = scaler.transform(X_new)

    pred = model.predict(X_new_scaled)[0]
    prob = model.predict_proba(X_new_scaled)[0]

    return {
        "prediction": "No-show" if pred == 1 else "Show",
        "probability_no_show": float(prob[1]),
        "probability_show": float(prob[0]),
        "confidence": float(max(prob))
    }


# =========================
# AUTO TRAIN IF FILES MISSING
# =========================

if not (os.path.exists(MODEL_FILE) and os.path.exists(SCALER_FILE) and os.path.exists(ENCODER_FILE)):
    print("⚠️ Model or preprocessing files not found. Training new model...")
    train_and_save()
