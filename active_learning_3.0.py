import os
import warnings
import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers.legacy import Adam

# -----------------------------
# 0. Reproducibility / clean output
# -----------------------------
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")

BASE_SEED = 32
random.seed(BASE_SEED)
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
def build_model(seed=None):
    if seed is not None:
        tf.keras.utils.set_random_seed(seed)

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
    return 1.0 - np.max(probs, axis=1)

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
        raise ValueError(f"Unknown strategy: {strategy}")

# -----------------------------
# 4. Active learning experiment
# -----------------------------
def run_active_learning(
    strategy,
    initial_idx,
    query_seed,
    base_model_seed,
    query_size=50,
    n_rounds=10,
    epochs=5
):
    rng = np.random.default_rng(query_seed)

    n_samples = len(X_pool)
    all_indices = np.arange(n_samples)

    labeled_idx = np.array(initial_idx, copy=True)
    unlabeled_idx = np.setdiff1d(all_indices, labeled_idx)

    test_accuracies = []
    labeled_sizes = []

    for round_num in range(n_rounds):
        # Same model seed across strategies within the same run/round
        round_model_seed = base_model_seed + round_num

        model = build_model(seed=round_model_seed)

        model.fit(
            X_pool[labeled_idx],
            y_pool_cat[labeled_idx],
            epochs=epochs,
            batch_size=32,
            verbose=0,
            shuffle=True
        )

        _, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
        test_accuracies.append(test_acc)
        labeled_sizes.append(len(labeled_idx))

        if round_num == n_rounds - 1:
            print(
                f"{strategy:17s} | final labeled={len(labeled_idx)} | final test_acc={test_acc:.4f}"
            )
            break

        probs = model.predict(X_pool[unlabeled_idx], verbose=0)
        chosen_local_idx = query_samples(probs, strategy, query_size, rng)
        chosen_global_idx = unlabeled_idx[chosen_local_idx]

        labeled_idx = np.concatenate([labeled_idx, chosen_global_idx])
        unlabeled_idx = np.setdiff1d(unlabeled_idx, chosen_global_idx)

    return labeled_sizes, test_accuracies

# -----------------------------
# 5. Run all strategies
# -----------------------------
strategies = ["random", "least_confidence", "margin", "entropy"]
n_runs = 5
initial_size = 50
query_size = 50
n_rounds = 10
epochs = 5

all_results = {strategy: [] for strategy in strategies}
sizes_reference = None

for run in range(n_runs):
    print(f"\n{'=' * 60}")
    print(f"RUN {run + 1}/{n_runs}")
    print(f"{'=' * 60}")

    # Same initial labeled set for all strategies in this run
    initial_seed = BASE_SEED + run
    initial_rng = np.random.default_rng(initial_seed)
    initial_idx = initial_rng.choice(np.arange(len(X_pool)), size=initial_size, replace=False)

    # Same model seed for all strategies in this run
    base_model_seed = 10000 + run

    for strategy in strategies:
        # Query randomness can differ by strategy after round 0
        # but keep it deterministic and simple
        query_seed = 20000 + run * 10 + strategies.index(strategy)

        print(f"Starting {strategy:17s} | run={run + 1}")

        labeled_sizes, test_accuracies = run_active_learning(
            strategy=strategy,
            initial_idx=initial_idx,
            query_seed=query_seed,
            base_model_seed=base_model_seed,
            query_size=query_size,
            n_rounds=n_rounds,
            epochs=epochs
        )

        all_results[strategy].append(test_accuracies)

        if sizes_reference is None:
            sizes_reference = labeled_sizes

print("\nDONE")
for strategy in strategies:
    print(f"{strategy:17s} -> {np.array(all_results[strategy]).shape}")

# -----------------------------
# 6. Mean results over runs
# -----------------------------
mean_results = {}
for strategy in strategies:
    acc_array = np.array(all_results[strategy])   # shape: (n_runs, n_rounds)
    mean_results[strategy] = acc_array.mean(axis=0)

# Optional: check whether first point is now identical (or extremely close)
print("\nMean accuracy at first round (300 labels):")
for strategy in strategies:
    print(f"{strategy:17s}: {mean_results[strategy][0]:.6f}")

# -----------------------------
# 7. Plot mean curves only
# -----------------------------
plt.figure(figsize=(10, 6))

nice_labels = {
    "random": "Random",
    "least_confidence": "Least confidence",
    "margin": "Margin",
    "entropy": "Entropy"
}

for strategy in strategies:
    acc_array = np.array(all_results[strategy])  #(n_runs, n_rounds)
    mean = acc_array.mean(axis=0)
    std = acc_array.std(axis=0)

    plt.plot(
        sizes_reference, mean,
        marker="o", linewidth=2.5, markersize=6,
        label=nice_labels[strategy]
    )
    plt.fill_between(
        sizes_reference,
        mean - std,
        mean + std,
        alpha=0.15
    )
plt.xlabel("Number of labeled samples", fontsize=12)
plt.ylabel("Mean test accuracy over 5 runs", fontsize=12)
plt.title("Active Learning on Fashion-MNIST", fontsize=14)
plt.xticks(sizes_reference)
plt.grid(True, alpha=0.3)
plt.legend(frameon=True)
plt.tight_layout()
plt.show()
