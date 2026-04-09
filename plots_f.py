import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

########### AI_GENERATED CODE ##########

def plot_single_convergence(gamma: float, history: list):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(len(history)), history, color='tab:blue', linewidth=1.5)
    if gamma > 0.02:
        ax.set_yscale('log')
    # ax.set_yscale('log')
    # Примусова установка цілих чисел для осі ітерацій
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective Function Value")
    ax.set_title(f"Gradient Descent Convergence (Gamma = {gamma:.4f})")
    ax.grid(True, which="both", ls="-", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"least_vals_gamma_{gamma:.4f}.png")


def plot_models_comparison(X, y, w_gd, w_sgd, w_mae):
    # Беремо лише другий стовпець матриці X (нормалізований зріст)
    heights = X[:, 1]

    fig, ax = plt.subplots(figsize=(10, 6))

    # 1. Точки датасету
    ax.scatter(heights, y, color='lightgray', alpha=0.6, label='Дані (Зріст/Вага)')

    # 2. Генеруємо координати для ліній (від мінімального до максимального зросту)
    x_line = np.array([np.min(heights), np.max(heights)])
    X_line = np.column_stack((np.ones(2), x_line))

    # 3. Будуємо лінії
    ax.plot(x_line, X_line @ w_gd, color='blue', linewidth=2, label='MSE (Gradient Descent)')
    ax.plot(x_line, X_line @ w_sgd, color='green', linewidth=2, linestyle='--', label='MSE (Stochastic GD)')
    ax.plot(x_line, X_line @ w_mae, color='red', linewidth=2, label='MAE (Subgradient Descent)')

    # Налаштування графіка
    ax.set_xlabel("Нормалізований зріст")
    ax.set_ylabel("Вага")
    ax.set_title("Порівняння моделей регресії")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("models_comparison.png")
    print("Графік збережено як 'models_comparison.png'")

    ########### END OF AI_GENERATED CODE ##########


if __name__ == '__main__':
    data = np.genfromtxt('data.csv', delimiter=',', skip_header=1, usecols=(1, 2))
    y = data[:, 1]

    heights = data[:, 0]
    mean_height = np.mean(heights)
    std_height = np.std(heights)
    heights_normalized = (heights - mean_height) / std_height

    X = np.column_stack((np.ones(len(data)), heights_normalized))
    plot_models_comparison(X, y, np.array([161.44,  29.69],), np.array([161.94 , 30.12]), np.array([160.9, 29.59]))