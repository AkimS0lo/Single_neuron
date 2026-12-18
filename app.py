
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from neuron import SingleNeuron
from pathlib import Path
# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Single Neuron - AI Lab",
    page_icon="",
    layout="wide"
)

st.title("Single Neuron")

st.write(
    "Generate two classes of Gaussian data, "
    "visualize them and train an artificial neuron."
)


# -----------------------------
# SIDEBAR - DATA SETTINGS
# -----------------------------

st.sidebar.header("Dataset configuration")

dataset_source = st.sidebar.selectbox(
    "Dataset source",
    ["Gaussian", "Pong"]
)

modes_per_class = st.sidebar.slider(
    "Gaussian modes per class",
    min_value=1,
    max_value=5,
    value=2
)

samples_per_mode = st.sidebar.slider(
    "Samples per mode",
    min_value=10,
    max_value=500,
    value=100,
    step=10
)


# -----------------------------
# DATA GENERATION
# -----------------------------

def generate_gaussian_data(modes_per_class, samples_per_mode):

    rng = np.random.default_rng()

    X_parts = []
    y_parts = []

    for class_label in (0, 1):

        for mode in range(modes_per_class):

            mean = rng.uniform(-1.0, 1.0, size=2)

            variances = rng.uniform(
                0.02,
                0.12,
                size=2
            )

            covariance = np.diag(variances)

            samples = rng.multivariate_normal(
                mean,
                covariance,
                size=samples_per_mode
            )

            X_parts.append(samples)

            y_parts.append(
                np.full(samples_per_mode, class_label)
            )

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)

    return X, y




st.sidebar.header("Neuron configuration")

ACTIVATION_LABELS = {
    "heaviside": "Heaviside",
    "logistic": "Logistic",
    "sin": "Sin",
    "tanh": "Tanh",
    "sign": "Sign",
    "relu": "ReLU",
    "leaky_relu": "Leaky ReLU",
}
activation_names = list(ACTIVATION_LABELS)
activation_thresholds = {
    "heaviside": 0.5, "logistic": 0.5, "sin": 0.0,
    "tanh": 0.0, "sign": 0.0, "relu": 0.5, "leaky_relu": 0.5,
}
selected_activations = st.sidebar.multiselect(
    "Activation functions to compare",
    options=activation_names,
    default=["heaviside", "logistic", "sin", "tanh"],
    format_func=lambda name: ACTIVATION_LABELS[name],
)
st.sidebar.caption(
    "ReLU and Leaky ReLU use a 0.1× learning-rate scale for stable training."
)


learning_rate = st.sidebar.slider(
    "Learning rate",
    min_value=0.01,
    max_value=1.0,
    value=0.1,
    step=0.01
)

epochs = st.sidebar.slider(
    "Training epochs",
    min_value=10,
    max_value=1000,
    value=100,
    step=10
)

use_variable_rate = st.sidebar.checkbox("Use variable learning rate")
if use_variable_rate:
    rate_min, rate_max = st.sidebar.slider(
        "Learning rate range", min_value=0.01, max_value=1.0,
        value=(0.01, 0.1), step=0.01
    )

if st.sidebar.button("Reset model"):
    st.session_state.pop("comparison", None)
    st.session_state.pop("split_data", None)
    st.rerun()

# -----------------------------
# GENERATE DATASET
# -----------------------------

if st.sidebar.button("Generate dataset"):

    if dataset_source == "Gaussian":

        X, y = generate_gaussian_data(
            modes_per_class,
            samples_per_mode
        )

    else:
        csv_path = Path(__file__).parent / "pong_samples.csv"

        data = np.genfromtxt(
            csv_path,
            delimiter=",",
            names=True
        )

        X = np.column_stack((
            data["x_diff"],
            data["y_diff"]
        ))

        y = data["label"].astype(int)

    st.session_state["X"] = X
    st.session_state["y"] = y
    st.session_state["dataset_source"] = dataset_source

    st.session_state.pop("comparison", None)
    st.session_state.pop("split_data", None)



# -----------------------------
# DATA VISUALIZATION
# -----------------------------

st.header("Dataset visualization")

if "X" in st.session_state:

    X = st.session_state["X"]
    y = st.session_state["y"]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.scatter(
        X[y == 0, 0],
        X[y == 0, 1],
        color="blue",
        label="Class 0",
        alpha=0.6
    )

    ax.scatter(
        X[y == 1, 0],
        X[y == 1, 1],
        color="orange",
        label="Class 1",
        alpha=0.6
    )

    ax.set_xlabel("Feature X1")
    ax.set_ylabel("Feature X2")
    ax.set_title(
        f"{st.session_state['dataset_source']} Dataset"
    )
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)

    st.write(f"Total samples: {len(X)}")
    st.write(f"Class 0: {np.sum(y == 0)}")
    st.write(f"Class 1: {np.sum(y == 1)}")

else:

    st.info("Click 'Generate dataset' to create data.")




# -----------------------------
# DATASET SPLITTING
# -----------------------------

def split_dataset(X, y, test_ratio=0.2, seed=42):

    rng = np.random.default_rng(seed)

    train_indices = []
    test_indices = []

    for class_label in (0, 1):

        class_indices = np.where(y == class_label)[0]

        rng.shuffle(class_indices)

        test_size = int(len(class_indices) * test_ratio)

        test_indices.extend(class_indices[:test_size])
        train_indices.extend(class_indices[test_size:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    return (
        X[train_indices],
        X[test_indices],
        y[train_indices],
        y[test_indices]
    )

def normalize_data(X_train, X_test):


    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)

    std[std == 0] = 1

    X_train_normalized = (X_train - mean) / std
    X_test_normalized = (X_test - mean) / std

    return X_train_normalized, X_test_normalized, mean, std

# -----------------------------
# NEURON TRAINING AND COMPARISON
# -----------------------------

st.header("Neuron training")

if "X" in st.session_state:

    test_ratio = st.slider(
        "Test data percentage",
        min_value=10,
        max_value=40,
        value=20,
        step=5
    )

    st.write(
        f"Training data: {100 - test_ratio}% | "
        f"Test data: {test_ratio}%"
    )

    compare_clicked = st.button("Compare activation functions")
    if compare_clicked and not selected_activations:
        st.warning("Select at least one activation function first.")

    if compare_clicked and selected_activations:

        X = st.session_state["X"]
        y = st.session_state["y"]

        X_train_raw, X_test_raw, y_train, y_test = split_dataset(
            X,
            y,
            test_ratio=test_ratio / 100,
            seed=42
        )

        X_train, X_test, data_mean, data_std = normalize_data(
            X_train_raw,
            X_test_raw
        )

        st.session_state["split_data"] = (
            X_train_raw,
            X_test_raw,
            y_train,
            y_test,
            data_mean,
            data_std
        )

        results = {}

        for activation_name in selected_activations:

            np.random.seed(42)

            neuron = SingleNeuron(
                activation=activation_name,
                learning_rate=learning_rate
            )

            if activation_name in ("relu", "leaky_relu"):

                class_0_center = X_train[y_train == 0].mean(axis=0)
                class_1_center = X_train[y_train == 1].mean(axis=0)
                direction = class_1_center - class_0_center
                neuron.weights[:2] = direction
                neuron.weights[2] = -np.dot(
                    (class_0_center + class_1_center) / 2,
                    direction
                )

            train_options = {}
            rate_scale = 0.1 if activation_name in ("relu", "leaky_relu") else 1.0
            neuron.learning_rate *= rate_scale
            if use_variable_rate:
                train_options.update(
                    learning_rate_min=rate_min * rate_scale,
                    learning_rate_max=rate_max * rate_scale,
                )
            neuron.train(X_train, y_train, epochs=epochs, **train_options)

            train_predictions = neuron.predict(X_train)
            threshold = activation_thresholds[activation_name]
            train_classes = (
                train_predictions >= threshold if threshold == 0.5
                else train_predictions > threshold
            ).astype(int)

            train_accuracy = np.mean(
                train_classes == y_train
            ) * 100

            test_predictions = neuron.predict(X_test)
            test_classes = (
                test_predictions >= threshold if threshold == 0.5
                else test_predictions > threshold
            ).astype(int)

            test_accuracy = np.mean(
                test_classes == y_test
            ) * 100

            correct_predictions = np.sum(
                test_classes == y_test
            )

            incorrect_predictions = np.sum(
                test_classes != y_test
            )

            results[activation_name] = {
                "neuron": neuron,
                "train_accuracy": train_accuracy,
                "test_accuracy": test_accuracy,
                "weights": neuron.weights.copy(),
                "correct_predictions": correct_predictions,
                "incorrect_predictions": incorrect_predictions
            }

        st.session_state["comparison"] = results


    # -----------------------------
    # DISPLAY COMPARISON
    # -----------------------------

    if "comparison" in st.session_state:

        results = st.session_state["comparison"]

        st.subheader("Comparison results")

        columns = st.columns(min(3, len(results)))

        for index, (activation_name, result) in enumerate(results.items()):
            with columns[index % len(columns)]:

                st.markdown(
                    f"### {ACTIVATION_LABELS[activation_name]}"
                )

                st.metric(
                    "Training accuracy",
                    f"{result['train_accuracy']:.2f}%"
                )

                st.metric("Test accuracy", f"{result['test_accuracy']:.2f}%")

                st.metric(
                    "Correct predictions",
                    int(result["correct_predictions"])
                )

                st.metric(
                    "Incorrect predictions",
                    int(result["incorrect_predictions"])
                )

                st.write("Learned weights:")
                st.write(result["weights"])

        # -----------------------------
        # DECISION BOUNDARY
        # -----------------------------

        st.subheader("Decision boundary")

        selected_activation = st.selectbox(
            "Select activation function to visualize",
            list(results),
            format_func=lambda name: ACTIVATION_LABELS[name],
        )

        (X_train_raw,
         X_test_raw,
         y_train,
         y_test,
         data_mean,
         data_std
                    ) = st.session_state["split_data"]

        X_all = st.session_state["X"]
        y_all = st.session_state["y"]

        neuron = results[selected_activation]["neuron"]

        x_min = X_all[:, 0].min() - 0.3
        x_max = X_all[:, 0].max() + 0.3

        y_min = X_all[:, 1].min() - 0.3
        y_max = X_all[:, 1].max() + 0.3

        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 300),
            np.linspace(y_min, y_max, 300)
        )

        grid = np.c_[xx.ravel(), yy.ravel()]

        grid_normalized = (grid - data_mean) / data_std

        Z = neuron.predict(grid_normalized)
        Z = Z.reshape(xx.shape)

        fig, ax = plt.subplots(figsize=(9, 6))

        boundary_threshold = activation_thresholds[selected_activation]
        classes = (
            Z >= boundary_threshold if boundary_threshold == 0.5
            else Z > boundary_threshold
        ).astype(int)
        ax.contourf(xx, yy, classes, levels=[-0.5, 0.5, 1.5],
                    colors=["#8db8e8", "#f3bd70"], alpha=0.35)

        ax.scatter(
            X_train_raw[y_train == 0, 0],
            X_train_raw[y_train == 0, 1],
            color="blue",
            label="Training class 0",
            alpha=0.5
        )


        ax.scatter(
            X_train_raw[y_train == 1, 0],
            X_train_raw[y_train == 1, 1],
            color="orange",
            label="Training class 1",
            alpha=0.5
        )

        ax.scatter(
            X_test_raw[:, 0],
            X_test_raw[:, 1],
            color="black",
            marker="x",
            label="Test samples",
            alpha=0.7
        )

        if np.min(Z) <= boundary_threshold <= np.max(Z):
            ax.contour(xx, yy, Z, levels=[boundary_threshold], colors="black")

        ax.set_xlabel("Feature X1")
        ax.set_ylabel("Feature X2")
        ax.set_title(
            f"Decision Boundary - {ACTIVATION_LABELS[selected_activation]}"
        )

        ax.legend()
        ax.grid(True)

        st.pyplot(fig)

else:
    st.info("Generate a dataset before training.")
