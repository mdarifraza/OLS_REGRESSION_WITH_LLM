import matplotlib.pyplot as plt

def plot_regression(X, Y, b0, b1, X_new=None, Y_new=None):
    y_line = b0 + b1 * X
    fig, ax = plt.subplots()
    ax.scatter(X, Y, label="Actual Data")
    ax.plot(X, y_line, color="red", label="Regression Line")
    if X_new is not None and Y_new is not None:
        ax.scatter(X_new, Y_new, color="green", s=100, label="Predicted Point")
        ax.axvline(X_new, linestyle="--")
        ax.axhline(Y_new, linestyle="--")
        ax.text(X_new, Y_new, f"{X_new},{Y_new:.2f}")
    ax.set_xlabel("Hours Studied")
    ax.set_ylabel("Grades Obtained")
    ax.set_title("OLS Regression")
    ax.legend()
    return fig
