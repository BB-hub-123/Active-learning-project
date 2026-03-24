import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers.legacy import Adam
import os

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
tf.get_logger().setLevel('ERROR')

import warnings
warnings.filterwarnings("ignore")

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
BASE_SEED = 32
np.random.seed(BASE_SEED)
tf.random.set_seed(BASE_SEED)

# -----------------------------
# 1. Load Fashion-MNIST
# -----------------------------
(train_X, train_y), (test_X, test_y) = fashion_mnist.load_data()

train_X = train_X.reshape(-1, 28, 28, 1).astype("float32") / 255.0
test_X = test_X.reshape(-1, 28, 28, 1).astype("float32") / 255.0

train_y_cat = to_categorical(train_y, 10)
test_y_cat = to_categorical(test_y, 10)

N_TRAIN = 10000
N_TEST = 2000

X_pool = train_X[:N_TRAIN]
y_pool = train_y[:N_TRAIN]
y_pool_cat = train_y_cat[:N_TRAIN]

X_test = test_X[:N_TEST]
y_test_cat = test_y_cat[:N_TEST]

# -----------------------------
# 2. CNN model
# -----------------------------
def build_model():
    model = Sequential([
        Input(shape=(28, 28, 1)),
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer=Adam(),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# -----------------------------
# 3. Query strategies
# -----------------------------
def least_confidence(probs):
    return 1 - np.max(probs, axis=1)

def margin_sampling(probs):
    sorted_probs = -np.sort(-probs, axis=1)
    return sorted_probs[:, 0] - sorted_probs[:, 1]

def entropy_sampling(probs):
    eps = 1e-10
    return -np.sum(probs * np.log(probs + eps), axis=1)

def query_samples(probs, strategy, n_query, rng):
    if strategy == "random":
        return rng.choice(len(probs), size=n_query, replace=False)
    elif strategy == "least_confidence":
        scores = least_confidence(probs)
        return np.argsort(scores)[-n_query:]
    elif strategy == "margin":
        scores = margin_sampling(probs)
        return np.argsort(scores)[:n_query]
    elif strategy == "entropy":
        scores = entropy_sampling(probs)
        return np.argsort(scores)[-n_query:]
    else:
        raise ValueError("Unknown strategy")

# -----------------------------
# 4. Active learning experiment
# -----------------------------
def run_active_learning(strategy, initial_size=300, query_size=50, n_rounds=10, epochs=5, seed=32):
    rng = np.random.default_rng(seed)
    tf.random.set_seed(seed)

    n_samples = len(X_pool)
    all_indices = np.arange(n_samples)

    labeled_idx = rng.choice(all_indices, size=initial_size, replace=False)
    unlabeled_idx = np.setdiff1d(all_indices, labeled_idx)

    test_accuracies = []
    labeled_sizes = []

    for round_num in range(n_rounds):
        model = build_model()
        model.fit(
            X_pool[labeled_idx],
            y_pool_cat[labeled_idx],
            epochs=epochs,
            batch_size=32,
            verbose=0
        )

        _, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
        test_accuracies.append(test_acc)
        labeled_sizes.append(len(labeled_idx))

        if round_num == n_rounds - 1:
            print(
                f"{strategy} | seed={seed} | completed run "
                f"| final test_acc={test_acc:.4f}"
            )

        if round_num == n_rounds - 1:
            break

        probs = model.predict(X_pool[unlabeled_idx], verbose=0)
        chosen_local_idx = query_samples(probs, strategy, query_size, rng)
        chosen_global_idx = unlabeled_idx[chosen_local_idx]

        labeled_idx = np.concatenate([labeled_idx, chosen_global_idx])
        unlabeled_idx = np.setdiff1d(unlabeled_idx, chosen_global_idx)

    return labeled_sizes, test_accuracies

# -----------------------------
# 5. Run all strategies 5 times
# -----------------------------
strategies = ["random", "least_confidence", "margin", "entropy"]
n_runs = 5

all_results = {strategy: [] for strategy in strategies}
sizes_reference = None

for strategy in strategies:
    print(f"\n===== Strategy: {strategy} =====")
    for run in range(n_runs):
        run_seed = BASE_SEED + run
        print(f"Starting run {run+1}/{n_runs} for {strategy} (seed={run_seed})")

        labeled_sizes, test_accuracies = run_active_learning(
            strategy=strategy,
            initial_size=300,
            query_size=50,
            n_rounds=10,
            epochs=5,
            seed=run_seed
        )

        all_results[strategy].append(test_accuracies)

        print(f"Finished run {run+1}/{n_runs} for {strategy}")

        if sizes_reference is None:
            sizes_reference = labeled_sizes

print("\nDONE")
for strategy in strategies:
    print(strategy, np.array(all_results[strategy]).shape)

# -----------------------------
# 6. Plot mean ± std
# -----------------------------
plt.figure(figsize=(10, 6))

for strategy in strategies:
    acc_array = np.array(all_results[strategy])
    mean_acc = acc_array.mean(axis=0)
    std_acc = acc_array.std(axis=0)

    plt.plot(sizes_reference, mean_acc, marker="o", linewidth=2, label=strategy)
    plt.fill_between(
        sizes_reference,
        mean_acc - std_acc,
        mean_acc + std_acc,
        alpha=0.2
    )

plt.xlabel("Number of labeled samples")
plt.ylabel("Test accuracy")
plt.title("Active Learning on Fashion-MNIST (mean ± std over 5 runs)")
plt.legend()
plt.grid(True)
plt.show()