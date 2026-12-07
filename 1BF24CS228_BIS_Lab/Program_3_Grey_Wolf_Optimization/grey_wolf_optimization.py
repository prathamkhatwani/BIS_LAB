import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Read the input dataset (patients: Healthy vs Diseased)
data = load_breast_cancer()
X, y = StandardScaler().fit_transform(data.data), data.target
names = data.feature_names
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
# part of the training data is kept aside to compute the fitness of wolves
X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.3,
                                              random_state=1, stratify=y_tr)

# GWO parameters
N, T, D = 10, 30, X.shape[1]             # wolves, iterations, number of features
ALPHA_W, BETA_W = 0.8, 0.2               # weights in the fitness function


def fitness(mask):
    if mask.sum() == 0:
        return 1.0
    clf = KNeighborsClassifier(n_neighbors=5).fit(X_fit[:, mask == 1], y_fit)
    acc = accuracy_score(y_val, clf.predict(X_val[:, mask == 1]))
    return ALPHA_W * (1 - acc) + BETA_W * mask.sum() / D


def to_binary(pos):                      # sigmoid transfer -> 0/1
    return (np.random.rand(D) < 1 / (1 + np.exp(-10 * (pos - 0.5)))).astype(int)


# Generate N random wolves
pos = np.random.rand(N, D)
masks = np.array([to_binary(p) for p in pos])
fit = np.array([fitness(m) for m in masks])


def leaders():
    idx = np.argsort(fit)[:3]
    return [pos[i].copy() for i in idx], [masks[i].copy() for i in idx], [fit[i] for i in idx]


(alpha_p, beta_p, delta_p), (alpha_m, _, _), (alpha_f, _, _) = leaders()

for t in range(T):
    a = 2 - 2 * t / T
    for i in range(N):
        new = np.zeros(D)
        for leader in (alpha_p, beta_p, delta_p):
            r1, r2 = np.random.rand(D), np.random.rand(D)
            A, C = 2 * a * r1 - a, 2 * r2
            Dist = np.abs(C * leader - pos[i])
            new += leader - A * Dist
        pos[i] = np.clip(new / 3, 0, 1)
        masks[i] = to_binary(pos[i])
        fit[i] = fitness(masks[i])
    (alpha_p, beta_p, delta_p), (m, _, _), (f, _, _) = leaders()
    if f < alpha_f:
        alpha_f, alpha_m = f, m.copy()
    if (t + 1) % 5 == 0:
        print(f"Iteration {t+1:2d}: best fitness = {alpha_f:.4f}, "
              f"features selected = {alpha_m.sum()}")

# Final classification using only the selected features (alpha wolf)
sel = alpha_m == 1
print("\nSelected", sel.sum(), "of", D, "features:")
print([str(n) for n in names[sel]])

clf = KNeighborsClassifier(n_neighbors=5).fit(X_tr[:, sel], y_tr)
pred = clf.predict(X_te[:, sel])
base = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr).predict(X_te)

print("\nAll features     : accuracy = %.4f" % accuracy_score(y_te, base))
print("Selected features: accuracy = %.4f" % accuracy_score(y_te, pred))
print("Precision = %.4f" % precision_score(y_te, pred))
print("Recall    = %.4f" % recall_score(y_te, pred))
print("F1-score  = %.4f" % f1_score(y_te, pred))
