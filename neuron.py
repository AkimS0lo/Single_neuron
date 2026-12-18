import numpy as np
import matplotlib.pyplot as plt

def load_pong_data(filename="pong_samples.csv"):
    data = np.loadtxt(
        filename,
        delimiter=",",
        skiprows=1
    )

    X = data[:, :2]
    y = data[:, 2]

    return X, y


def normalize_data(X):
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)

    ranges = X_max - X_min
    ranges[ranges == 0] = 1

    X_normalized = (X - X_min) / ranges

    return X_normalized


def heaviside(s):
    return np.where(s >= 0, 1.0, 0.0)


def heaviside_derivative(s):
    return np.ones_like(s, dtype=float)


def logistic(s):
    s = np.clip(s, -500, 500)
    return 1.0 / (1.0 + np.exp(-s))


def logistic_derivative(s):
    y = logistic(s)
    return y * (1.0 - y)

def sin_activation(s):
    return np.sin(s)


def sin_derivative(s):
    return np.cos(s)


def tanh_activation(s):
    return np.tanh(s)


def tanh_derivative(s):
    y = np.tanh(s)
    return 1 - y ** 2


def sign_activation(s):
    return np.sign(s)


def sign_derivative(s):
    return np.ones_like(s, dtype=float)


def relu(s):
    return np.maximum(s, 0.0)


def relu_derivative(s):
    return (s > 0).astype(float)


def leaky_relu(s):
    return np.where(s > 0, s, 0.01 * s)


def leaky_relu_derivative(s):
    return np.where(s > 0, 1.0, 0.01)

class SingleNeuron:
    def __init__(self, activation="logistic", learning_rate=0.1):
        self.weights = np.random.uniform(-0.5, 0.5, size=3)
        if activation == "relu":

            self.weights[:2] = np.random.normal(0.0, 1.0, size=2)
            self.weights[2] = 0.1
        self.learning_rate = learning_rate
        self.activation_name = activation

        if activation == "heaviside":
            self.activation = heaviside
            self.derivative = heaviside_derivative

        elif activation == "logistic":
            self.activation = logistic
            self.derivative = logistic_derivative

        elif activation == "sin":
            self.activation = sin_activation
            self.derivative = sin_derivative

        elif activation == "tanh":
            self.activation = tanh_activation
            self.derivative = tanh_derivative

        elif activation == "sign":
            self.activation = sign_activation
            self.derivative = sign_derivative

        elif activation == "relu":
            self.activation = relu
            self.derivative = relu_derivative

        elif activation == "leaky_relu":
            self.activation = leaky_relu
            self.derivative = leaky_relu_derivative

        else:
            raise ValueError("Unknown activation function")

    def add_bias(self, X):

        return np.column_stack((X, np.ones(len(X))))

    def predict(self, X):
        X_bias = self.add_bias(X)
        s = np.dot(X_bias, self.weights)
        return self.activation(s)

    def train(self, X, y, epochs=100, learning_rate_min=None, learning_rate_max=None):
        X_bias = self.add_bias(X)
        y = np.asarray(y)
        targets = 2 * y - 1 if self.activation_name in ("sign", "sin", "tanh") else y

        if (learning_rate_min is None) != (learning_rate_max is None):
            raise ValueError("Both learning rate bounds must be provided")
        if learning_rate_min is not None and learning_rate_min > learning_rate_max:
            raise ValueError("Minimum learning rate cannot exceed maximum")

        for epoch in range(epochs):
            if learning_rate_min is None:
                epoch_learning_rate = self.learning_rate
            else:
                epoch_learning_rate = learning_rate_min + (
                    (learning_rate_max - learning_rate_min) / 2) * (1 + np.cos((epoch / epochs) * np.pi))

            indices = np.random.permutation(len(X_bias))

            for i in indices:
                x_sample = X_bias[i]
                s = np.dot(x_sample, self.weights)
                prediction = self.activation(s)
                derivative = self.derivative(s)

                delta_weights = (
                    epoch_learning_rate * (targets[i] - prediction) * derivative * x_sample
                )

                self.weights += delta_weights

if __name__ == "__main__":
    X, y = load_pong_data()

    X_normalized = normalize_data(X)

    print("Original data shape:", X.shape)
    print("Normalized data shape:", X_normalized.shape)

    print("\nFirst 5 normalized samples:")
    print(X_normalized[:5])

    print("\nFirst 5 labels:")
    print(y[:5])
    test_values = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])

    print("\nHeaviside:")
    print(heaviside(test_values))

    print("\nLogistic:")
    print(logistic(test_values))

    print("\nLogistic derivative:")
    print(logistic_derivative(test_values))

    neuron = SingleNeuron(activation="logistic")

    predictions = neuron.predict(X_normalized[:5])

    print("\nInitial weights:")
    print(neuron.weights)

    print("\nPredictions:")
    print(predictions)




    # neuron = SingleNeuron(
    #     activation="logistic",
    #     learning_rate=0.1
    # )

    neuron = SingleNeuron(
    activation="heaviside",
    learning_rate=0.1
    )

    predictions_before = neuron.predict(X_normalized)

    neuron.train(
        X_normalized,
        y,
        epochs=100
    )

    predictions_after = neuron.predict(X_normalized)

    predicted_classes = (predictions_after >= 0.5).astype(int)

    accuracy = np.mean(predicted_classes == y) * 100

    print("\nWeights after training:")
    print(neuron.weights)

    print("\nAccuracy after training:")
    print(f"{accuracy:.2f}%")

    print("\nFirst 5 predictions after training:")
    print(predictions_after[:5])


    x_min, x_max = 0, 1
    y_min, y_max = 0, 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]

    Z = neuron.predict(grid)
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(9, 7))

    plt.contourf(
        xx, yy, Z,
        levels=[0, 0.5, 1],
        alpha=0.25
    )

    plt.scatter(
        X_normalized[y == 0, 0],
        X_normalized[y == 0, 1],
        color="blue",
        label="Class 0",
        alpha=0.5
    )

    plt.scatter(
        X_normalized[y == 1, 0],
        X_normalized[y == 1, 1],
        color="orange",
        label="Class 1",
        alpha=0.5
    )

    plt.contour(
        xx, yy, Z,
        levels=[0.5],
        colors="black"
    )

    plt.xlabel("X distance (normalized)")
    plt.ylabel("Y distance (normalized)")
    plt.title("Single Neuron Decision Boundary")
    plt.legend()
    plt.grid()
    plt.show()
