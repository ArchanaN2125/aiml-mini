"""
Emotion Recognition from Facial Expressions
Project ID: 711524cs010
Roll No: 45
Dataset: FER2013
Libraries: OpenCV, Keras
"""

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ─────────────────────────────────────────────
# Suppress TensorFlow warnings for cleaner output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Dense, Dropout,
                                     Flatten, BatchNormalization)
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                        ReduceLROnPlateau)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
IMG_SIZE   = 48          # FER2013 image size
BATCH_SIZE = 64
EPOCHS     = 50
NUM_CLASSES = 4          # happy, sad, angry, neutral

# FER2013 label indices we keep (mapped to our 4 classes)
# FER2013 classes: 0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral
EMOTION_LABELS = {0: "Angry", 1: "Happy", 2: "Neutral", 3: "Sad"}
EMOTION_COLORS = {
    "Angry":   (0,   0,   255),
    "Happy":   (0,   255, 0),
    "Neutral": (255, 255, 0),
    "Sad":     (255, 0,   0),
}

MODEL_PATH = "emotion_model.keras"
HAAR_PATH  = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


# ══════════════════════════════════════════════
# 1. DATA LOADING & PREPROCESSING
# ══════════════════════════════════════════════

def load_fer2013(data_dir: str):
    """
    Load FER2013 dataset from directory structure:
        data_dir/
            train/  angry/ happy/ neutral/ sad/
            test/   angry/ happy/ neutral/ sad/

    Falls back to synthetic data if directory not found (for demo purposes).
    """
    emotion_map = {"angry": 0, "happy": 1, "neutral": 2, "sad": 3}

    def load_split(split_dir):
        images, labels = [], []
        for emotion, idx in emotion_map.items():
            folder = os.path.join(split_dir, emotion)
            if not os.path.exists(folder):
                continue
            for fname in os.listdir(folder):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                path = os.path.join(folder, fname)
                img  = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                images.append(img)
                labels.append(idx)
        return np.array(images), np.array(labels)

    train_dir = os.path.join(data_dir, "train")
    test_dir  = os.path.join(data_dir, "test")

    if os.path.exists(train_dir):
        X_train, y_train = load_split(train_dir)
        X_test,  y_test  = load_split(test_dir)
    else:
        print("[INFO] FER2013 directory not found – generating synthetic data for demo.")
        X_train, y_train = _generate_synthetic_data(2800)
        X_test,  y_test  = _generate_synthetic_data(700)

    return X_train, y_train, X_test, y_test


def _generate_synthetic_data(n: int):
    """Generate grayscale noise images as stand-in for FER2013 (demo only)."""
    X = np.random.randint(0, 256, (n, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    y = np.random.randint(0, NUM_CLASSES, n)
    return X, y


def preprocess(X_train, y_train, X_test, y_test):
    """Normalize, reshape, and one-hot encode."""
    # Normalize to [0, 1]
    X_train = X_train.astype("float32") / 255.0
    X_test  = X_test.astype("float32")  / 255.0

    # Add channel dimension → (N, 48, 48, 1)
    X_train = np.expand_dims(X_train, -1)
    X_test  = np.expand_dims(X_test,  -1)

    # One-hot encode labels
    y_train = keras.utils.to_categorical(y_train, NUM_CLASSES)
    y_test  = keras.utils.to_categorical(y_test,  NUM_CLASSES)

    return X_train, y_train, X_test, y_test


def build_augmentation_generator():
    """Data augmentation to improve generalization."""
    return ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode="nearest",
    )


# ══════════════════════════════════════════════
# 2. MODEL ARCHITECTURE
# ══════════════════════════════════════════════

def build_model() -> Sequential:
    """
    Custom CNN architecture for emotion recognition.
    Input: (48, 48, 1)  Output: 4-class softmax
    """
    model = Sequential([
        # ── Block 1 ──────────────────────────
        Conv2D(32, (3, 3), padding="same", activation="relu",
               input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        BatchNormalization(),
        Conv2D(32, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # ── Block 2 ──────────────────────────
        Conv2D(64, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        Conv2D(64, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # ── Block 3 ──────────────────────────
        Conv2D(128, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        Conv2D(128, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # ── Classifier ───────────────────────
        Flatten(),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(NUM_CLASSES, activation="softmax"),
    ], name="EmotionCNN")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ══════════════════════════════════════════════
# 3. TRAINING
# ══════════════════════════════════════════════

def train_model(model, X_train, y_train, X_val, y_val):
    datagen = build_augmentation_generator()
    datagen.fit(X_train)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor="val_accuracy"),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5,
                          min_lr=1e-6, verbose=1),
    ]

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )
    return history


# ══════════════════════════════════════════════
# 4. EVALUATION & VISUALIZATION
# ══════════════════════════════════════════════

def plot_training_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history["accuracy"],     label="Train Accuracy", linewidth=2)
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy",   linewidth=2)
    ax1.set_title("Model Accuracy", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(history.history["loss"],     label="Train Loss", linewidth=2)
    ax2.plot(history.history["val_loss"], label="Val Loss",   linewidth=2)
    ax2.set_title("Model Loss", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    plt.show()
    print("[INFO] Training history saved → training_history.png")


def evaluate_model(model, X_test, y_test):
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)

    labels = list(EMOTION_LABELS.values())
    print("\n" + "═" * 50)
    print("CLASSIFICATION REPORT")
    print("═" * 50)
    print(classification_report(y_true, y_pred, target_names=labels))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()
    print("[INFO] Confusion matrix saved → confusion_matrix.png")


# ══════════════════════════════════════════════
# 5. STATIC IMAGE PREDICTION
# ══════════════════════════════════════════════

def predict_image(model, image_path: str):
    """Detect face(s) in a static image and classify emotions."""
    face_cascade = cv2.CascadeClassifier(HAAR_PATH)
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30)
    )

    if len(faces) == 0:
        print("[WARNING] No face detected in the image.")
        return

    for (x, y, w, h) in faces:
        roi = gray[y:y + h, x:x + w]
        roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
        roi = roi.astype("float32") / 255.0
        roi = np.expand_dims(roi, axis=(0, -1))   # (1, 48, 48, 1)

        preds       = model.predict(roi, verbose=0)[0]
        emotion_idx = int(np.argmax(preds))
        emotion     = EMOTION_LABELS[emotion_idx]
        confidence  = preds[emotion_idx] * 100
        color       = EMOTION_COLORS[emotion]

        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        label = f"{emotion}: {confidence:.1f}%"
        cv2.putText(img, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

        print(f"[RESULT] Detected '{emotion}' with {confidence:.1f}% confidence")

    cv2.imshow("Emotion Detection - Static Image", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ══════════════════════════════════════════════
# 6. REAL-TIME WEBCAM DETECTION
# ══════════════════════════════════════════════

def run_realtime(model):
    """
    Real-time emotion detection via webcam.
    Press 'q' to quit, 's' to save a screenshot.
    """
    face_cascade = cv2.CascadeClassifier(HAAR_PATH)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check device connection.")
        return

    print("[INFO] Real-time detection started. Press 'q' to quit, 's' to screenshot.")
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to grab frame.")
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        for (x, y, w, h) in faces:
            roi = gray[y:y + h, x:x + w]
            roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
            roi = roi.astype("float32") / 255.0
            roi = np.expand_dims(roi, axis=(0, -1))

            preds       = model.predict(roi, verbose=0)[0]
            emotion_idx = int(np.argmax(preds))
            emotion     = EMOTION_LABELS[emotion_idx]
            confidence  = preds[emotion_idx] * 100
            color       = EMOTION_COLORS[emotion]

            # Draw bounding box and label
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{emotion} ({confidence:.0f}%)",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

            # Mini probability bars
            bar_x = x + w + 10
            for i, (emo, prob) in enumerate(zip(EMOTION_LABELS.values(), preds)):
                bar_len = int(prob * 100)
                bar_color = EMOTION_COLORS[emo]
                cv2.rectangle(frame,
                              (bar_x, y + i * 22),
                              (bar_x + bar_len, y + i * 22 + 16),
                              bar_color, -1)
                cv2.putText(frame, f"{emo[:3]}:{prob:.2f}",
                            (bar_x + 105, y + i * 22 + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # FPS / help overlay
        cv2.putText(frame, "Press 'q' quit | 's' screenshot",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("Emotion Detection - Real-Time", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            fname = f"screenshot_{frame_idx:04d}.png"
            cv2.imwrite(fname, frame)
            print(f"[INFO] Screenshot saved → {fname}")
            frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Real-time detection stopped.")


# ══════════════════════════════════════════════
# 7. MAIN PIPELINE
# ══════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Emotion Recognition — Project 711524cs010 (Roll: 45)")
    print("=" * 60)

    # ── Load data ────────────────────────────
    DATA_DIR = "fer2013"   # ← Change this to your FER2013 dataset path
    X_train_raw, y_train_raw, X_test_raw, y_test_raw = load_fer2013(DATA_DIR)

    X_train, y_train, X_test, y_test = preprocess(
        X_train_raw, y_train_raw, X_test_raw, y_test_raw
    )

    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )

    print(f"[INFO] Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | "
          f"Test: {X_test.shape[0]} samples")

    # ── Build / Load model ───────────────────
    if os.path.exists(MODEL_PATH):
        print(f"[INFO] Loading saved model from {MODEL_PATH}")
        model = load_model(MODEL_PATH)
    else:
        print("[INFO] Building new model …")
        model = build_model()
        model.summary()

        print("\n[INFO] Starting training …")
        history = train_model(model, X_train, y_train, X_val, y_val)
        plot_training_history(history)

    # ── Evaluate ─────────────────────────────
    print("\n[INFO] Evaluating on test set …")
    evaluate_model(model, X_test, y_test)

    # ── Static image prediction ───────────────
    test_img = "test_face.jpg"   # ← Replace with your image path
    if os.path.exists(test_img):
        print(f"\n[INFO] Predicting emotion for {test_img} …")
        predict_image(model, test_img)

    # ── Real-time webcam ──────────────────────
    answer = input("\nStart real-time webcam detection? [y/N]: ").strip().lower()
    if answer == "y":
        run_realtime(model)

    print("\n[INFO] Done.")


if __name__ == "__main__":
    main()
