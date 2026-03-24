import os
import numpy as np
import matplotlib.pyplot as plt
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.utils import to_categorical
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split

np.random.seed(32)

# ── 1. Load & preprocess MNIST ───────────────────────────────────────────────
(train_X, train_y), (test_X, test_y) = mnist.load_data()

train_X = train_X.reshape(-1, 28, 28, 1).astype('float32') / 255.0
test_X  = test_X.reshape(-1,  28, 28, 1).astype('float32') / 255.0

train_y_cat = to_categorical(train_y, 10)
test_y_cat  = to_categorical(test_y,  10)

N_TRAIN, N_TEST = 4_000, 2_000
X_tr, y_tr = train_X[:N_TRAIN], train_y_cat[:N_TRAIN]
X_te, y_te = test_X[:N_TEST],   test_y_cat[:N_TEST]

# ── Proper three-way split ───────────────
# Tuning uses validation accuracy only; test set is touched exactly once at the end.
X_train, X_val, y_train, y_val = train_test_split(
    X_tr, y_tr,
    test_size=0.2,
    random_state=32,
    stratify=train_y[:N_TRAIN],
)

print("Data splits:")
print(f"  Train : {X_train.shape[0]} samples")
print(f"  Val   : {X_val.shape[0]}  samples  (used as tuning signal)")
print(f"  Test  : {X_te.shape[0]}   samples  (touched only for final evaluation)")


# ── 2. Model builder ──────────────────────────────────────────────────────────
# Single conv block kept shallow on purpose so num_filters is the capacity
# bottleneck — its effect is clearly visible in the surrogate heatmap.

def build_model(num_filters: int, dense_units: int, dropout_rate: float) -> Sequential:
    model = Sequential([
        Input(shape=(28, 28, 1)),
        Conv2D(int(num_filters), (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(int(dense_units), activation='relu'),
        Dropout(dropout_rate),
        Dense(10, activation='softmax'),
    ])
    model.compile(
        optimizer=Adam(),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


def build_and_evaluate(
    batch_size: int, num_filters: int, dense_units: int, dropout_rate: float,
    epochs: int = 3,
) -> float:
    """Train on X_train, return VALIDATION accuracy (never touches test set)."""
    model = build_model(num_filters, dense_units, dropout_rate)
    early_stop = EarlyStopping(monitor='val_accuracy', patience=2,
                               restore_best_weights=True)
    model.fit(
        X_train, y_train,
        batch_size=int(batch_size),
        epochs=epochs,
        validation_data=(X_val, y_val),
        callbacks=[early_stop],
        verbose=0,
    )
    _, val_acc = model.evaluate(X_val, y_val, verbose=0)
    return float(val_acc)


def train_final_and_test(
    batch_size: int, num_filters: int, dense_units: int, dropout_rate: float,
    epochs: int = 5,
) -> float:
    """Retrain on train+val combined, evaluate ONCE on held-out test set."""
    X_final = np.concatenate([X_train, X_val], axis=0)
    y_final = np.concatenate([y_train, y_val], axis=0)
    model = build_model(num_filters, dense_units, dropout_rate)
    model.fit(X_final, y_final, batch_size=int(batch_size),
              epochs=epochs, verbose=0)
    _, test_acc = model.evaluate(X_te, y_te, verbose=0)
    return float(test_acc)
