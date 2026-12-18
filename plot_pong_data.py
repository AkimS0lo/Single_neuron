import numpy as np
import matplotlib.pyplot as plt


data = np.loadtxt(
    "pong_samples.csv",
    delimiter=",",
    skiprows=1
)


X = data[:, :2]
y = data[:, 2]

class_0 = X[y == 0]
class_1 = X[y == 1]

plt.figure(figsize=(8, 6))

plt.scatter(
    class_0[:, 0],
    class_0[:, 1],
    color="blue",
    label="Class 0",
    alpha=0.5
)

plt.scatter(
    class_1[:, 0],
    class_1[:, 1],
    color="orange",
    label="Class 1",
    alpha=0.5
)

plt.xlabel("X distance")
plt.ylabel("Y distance")
plt.title("Pong training samples")
plt.legend()
plt.grid()

plt.show()