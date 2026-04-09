import numpy as np


def calculate_objective_mae(X, w, y) -> float:
    return np.mean(np.abs(X @ w - y))


def compute_subgradient_mae(X, w, y):
    n = X.shape[0]
    errors = X @ w - y

    if np.any(errors == 0.0):
        print("We are a non-differentiable point!")
    return (X.T @ np.sign(X @ w - y)) / n


def gradient_descent(X, w, y, gamma):
    counter = 0
    func_values = [calculate_objective_mae(X, w, y, )]
    print(f"Iteration {counter}: func value is {func_values[0]:.2e}")

    val_best = func_values[0]
    w_best = w

    while counter < X.shape[0] * 2:

        try:
            grad = compute_subgradient_mae(X, w, y)
            current_gamma = gamma / np.sqrt(counter + 1)
            w = w - current_gamma * grad
            f_value = calculate_objective_mae(X, w, y)

            if val_best - f_value > 0.01:
                val_best = f_value
                w_best = w
                print(f"Iteration {counter}: func value decreased to {f_value:.2f}")

            func_values.append(f_value)
            counter += 1

        except OverflowError:
            print(f"Divergence detected at iteration {counter}")
            break

        if counter % 10000 == 0:
            print(f"Iteration {counter}: func value is {f_value:.2e}")

    return w_best, val_best, func_values


if __name__ == '__main__':

    data = np.genfromtxt('data.csv', delimiter=',', skip_header=1, usecols=(1, 2))
    y = data[:, 1]

    heights = data[:, 0]
    mean_height = np.mean(heights)
    std_height = np.std(heights)
    heights_normalized = (heights - mean_height) / std_height

    X = np.column_stack((np.ones(len(data)), heights_normalized))

    beta = (np.linalg.norm(X, 2) ** 2) / X.shape[0]
    gamma = 1 / beta

    w_0 = np.array([0, 0])

    w, f_val, func_values = gradient_descent(X, w_0, y, 1/beta)
    print(f"Params found: {np.round(w, 2)}, MAE value = {f_val:.2f}")