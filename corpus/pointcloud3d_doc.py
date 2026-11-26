"""PointCloud3D - classifying 3D point clouds with rotation-invariant shape descriptors.

Linked to my internship at 3D AI Factory (ML on 3D data). Self-contained version: the
dataset is generated procedurally (5 shapes, random rotation, scale, anisotropy, sensor noise,
partial occlusion), so anyone can reproduce it without downloading scans.

Descriptors (no deep learning needed, works on a laptop):
  * D2 shape distribution: histogram of distances between random point pairs (Osada et al., 2002)
  * PCA eigenvalue ratios: linearity, planarity, sphericity
  * radial distribution from the centroid
Classifier: random forest, 5-fold cross-validation + held-out test, confusion matrix.

Usage:  python pointcloud3d.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import cross_val_score, train_test_split

OUT = Path(__file__).parent / "results"
SHAPES = ["sphere", "cube", "cylinder", "cone", "torus"]
N_POINTS = 1024


def sample(shape: str, rng: np.random.Generator) -> np.ndarray:
    n = N_POINTS
    if shape == "sphere":
        p = rng.normal(size=(n, 3)); p /= np.linalg.norm(p, axis=1, keepdims=True)
    elif shape == "cube":
        p = rng.uniform(-1, 1, (n, 3)); ax = rng.integers(0, 3, n); p[np.arange(n), ax] = rng.choice([-1, 1], n)
    elif shape == "cylinder":
        t = rng.uniform(0, 2 * np.pi, n); z = rng.uniform(-1, 1, n); p = np.c_[np.cos(t), np.sin(t), z]
    elif shape == "cone":
        t = rng.uniform(0, 2 * np.pi, n); h = np.sqrt(rng.uniform(0, 1, n)); p = np.c_[h * np.cos(t), h * np.sin(t), 1 - 2 * h]
    else:  # torus
        u, v = rng.uniform(0, 2 * np.pi, (2, n)); R, r = 1.0, rng.uniform(0.25, 0.45)
        p = np.c_[(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)]
    p *= rng.uniform(0.8, 1.2, 3)                                   # anisotropic scale
    p = Rotation.random(random_state=int(rng.integers(1 << 31))).apply(p)
    p += rng.normal(0, 0.02, p.shape)                               # sensor noise
    keep = p @ rng.normal(size=3) < rng.uniform(0.3, 2.0)           # partial occlusion
    p = p[keep] if keep.sum() > 300 else p
    return p * rng.uniform(0.5, 3.0)                                # global scale


def describe(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    c = p - p.mean(0)
    c /= np.sqrt((c ** 2).sum(1)).max()                              # scale invariance
    i, j = rng.integers(0, len(c), (2, 4000))
    d2 = np.histogram(np.linalg.norm(c[i] - c[j], axis=1), bins=24, range=(0, 2), density=True)[0]
    ev = np.sort(np.linalg.eigvalsh(np.cov(c.T)))[::-1]; ev = ev / ev.sum()
    eig = [(ev[0] - ev[1]) / ev[0], (ev[1] - ev[2]) / ev[0], ev[2] / ev[0]]
    rad = np.histogram(np.linalg.norm(c, axis=1), bins=12, range=(0, 1), density=True)[0]
    return np.r_[d2, eig, rad]


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    X, y, examples = [], [], {}
    for label, s in enumerate(SHAPES):
        for k in range(300):
            p = sample(s, rng)
            if k == 0: examples[s] = p
            X.append(describe(p, rng)); y.append(label)
    X, y = np.array(X), np.array(y)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    clf = RandomForestClassifier(n_estimators=400, random_state=0, n_jobs=-1)
    cv = cross_val_score(clf, Xtr, ytr, cv=5)
    clf.fit(Xtr, ytr); pred = clf.predict(Xte)
    acc = accuracy_score(yte, pred)
    report = classification_report(yte, pred, target_names=SHAPES, digits=3)
    fig, ax = plt.subplots(figsize=(4.6, 4), dpi=150)
    ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=SHAPES, cmap="Greys", ax=ax, colorbar=False)
    ax.set_title(f"Test accuracy {acc:.1%}", fontsize=9); fig.tight_layout(); fig.savefig(OUT / "confusion.png")
    fig = plt.figure(figsize=(10, 2.3), dpi=150)
    for k, s in enumerate(SHAPES):
        a = fig.add_subplot(1, 5, k + 1, projection="3d"); p = examples[s]
        a.scatter(p[:, 0], p[:, 1], p[:, 2], s=1, c=p[:, 2], cmap="copper"); a.set_title(s, fontsize=8); a.set_axis_off()
    fig.tight_layout(); fig.savefig(OUT / "samples.png")
    txt = (f"# PointCloud3D results\n\n1,500 generated clouds (300 per class), 75/25 split.\n\n"
           f"- 5-fold CV accuracy (train): {cv.mean():.1%} ± {cv.std():.1%}\n- Held-out test accuracy: {acc:.1%}\n\n```\n{report}```\n")
    (OUT / "RESULTS.md").write_text(txt, encoding="utf-8"); print(txt)


if __name__ == "__main__":
    main()
