import numpy as np

from plots_f import plot_single_convergence


def calculate_objective(X, w, y) -> float:
    n = X.shape[0]
    return (np.linalg.norm(X @ w - y) ** 2) / (2 * n)


def compute_gradient(X, w, y):
    n = X.shape[0]
    return (X.T @ (X @ w - y)) / n


def gradient_descent(X, w, y, gamma):
    counter = 0
    func_values = [calculate_objective(X, w, y, )]
    print(f"Iteration {counter}: func value is {func_values[0]:.2e}")
    grad = compute_gradient(X, w, y)

    while counter < 100 and np.linalg.norm(grad) > 1e-4:

        try:
            grad = compute_gradient(X, w, y)
            w = w - gamma * grad
            f_value = calculate_objective(X, w, y)
            func_values.append(f_value)
            counter += 1
            # print(f"{np.linalg.norm(grad):.2e}")

        except OverflowError:
            print(f"Divergence detected at iteration {counter}")
            break

        if counter % 10 == 0:
            print(f"Iteration {counter}: func value is {f_value:.2e}")
            print(f"    Grad norm is {np.linalg.norm(grad):.2f}")

    return w, func_values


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

    w, func_values = gradient_descent(X, w_0, y, 1/beta)
    print(f"Params found: {np.round(w, 2)}, MSE value = {func_values[-1]:.2f}")


