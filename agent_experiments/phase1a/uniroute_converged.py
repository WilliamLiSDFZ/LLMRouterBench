"""UniRoute §5.2 linear LearnedMap with an explicit first-order stopping criterion."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.cluster import KMeans

from agent_experiments.paper_methods.uniroute import _loss


GRAD_TOL = 1e-5


def predict(x_train, y_train, train_groups, x_eval, seed, *, k=32):
    """Keep the original objective, initialization and order of training examples."""
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x_train)
    rates = np.zeros((k, y_train.shape[1]))
    np.add.at(rates, labels, y_train)
    sizes = np.bincount(labels, minlength=k)
    rates /= np.maximum(sizes[:, None], 1)
    rates[sizes == 0] = y_train.mean(axis=0)

    x = np.asarray(x_train, dtype=np.float64)
    fit = minimize(_loss, np.zeros(x.shape[1] * k), args=(x, y_train, rates.clip(1e-6, 1 - 1e-6)),
                   method="L-BFGS-B", jac=True,
                   options={"gtol": GRAD_TOL, "ftol": 1e-14, "maxiter": 5000, "maxls": 50})
    # A small change in the objective alone does not establish stationarity.
    grad = float(np.linalg.norm(fit.jac, ord=np.inf))
    if not (fit.success and np.isfinite(fit.fun) and grad <= GRAD_TOL):
        raise RuntimeError(f"UniRoute k={k} failed after {fit.nit} iterations "
                           f"(status={fit.status}, loss={fit.fun:.8g}, |grad|_inf={grad:.4g}): {fit.message}")
    membership = softmax(x_eval @ fit.x.reshape(x.shape[1], k), axis=1)
    diagnostics = dict(status=int(fit.status), message=str(fit.message), iterations=int(fit.nit),
                       objective=float(fit.fun), gradient_inf=grad, gradient_tolerance=GRAD_TOL)
    return (membership @ rates).argmax(axis=1), diagnostics
