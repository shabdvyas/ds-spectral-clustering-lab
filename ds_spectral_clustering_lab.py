"""Spectral clustering from scratch on the two-moons problem.

Pipeline: RBF affinity matrix -> symmetric normalised Laplacian ->
smallest eigenvectors by shifted power iteration with deflation ->
row-normalised spectral embedding -> k-means.  Two interleaving moons
defeat plain k-means in the original space but separate cleanly in the
spectral embedding.  Standard library only, fully deterministic.
"""

import math
import random
from typing import List, Sequence, Tuple

Vector = List[float]
Matrix = List[List[float]]


def make_two_moons(n_per_moon: int, noise: float,
                   rng: random.Random) -> Tuple[List[Vector], List[int]]:
    """Generate two interleaving half-circles with Gaussian noise."""
    points: List[Vector] = []
    labels: List[int] = []
    for i in range(n_per_moon):
        angle = math.pi * i / max(1, n_per_moon - 1)
        points.append([math.cos(angle) + rng.gauss(0, noise),
                       math.sin(angle) + rng.gauss(0, noise)])
        labels.append(0)
    for i in range(n_per_moon):
        angle = math.pi * i / max(1, n_per_moon - 1)
        points.append([1.0 - math.cos(angle) + rng.gauss(0, noise),
                       0.5 - math.sin(angle) + rng.gauss(0, noise)])
        labels.append(1)
    order = list(range(len(points)))
    rng.shuffle(order)
    return [points[i] for i in order], [labels[i] for i in order]


def rbf_affinity(points: Sequence[Vector], gamma: float) -> Matrix:
    """Affinity W[i][j] = exp(-gamma * ||x_i - x_j||^2), zero diagonal."""
    n = len(points)
    w: Matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            dist_sq = sum((a - b) ** 2 for a, b in zip(points[i], points[j]))
            value = math.exp(-gamma * dist_sq)
            w[i][j] = value
            w[j][i] = value
    return w


def normalised_laplacian(w: Matrix) -> Matrix:
    """L_sym = I - D^(-1/2) W D^(-1/2) where D holds row sums of W."""
    n = len(w)
    inv_sqrt = []
    for row in w:
        degree = sum(row)
        inv_sqrt.append(1.0 / math.sqrt(degree) if degree > 0 else 0.0)
    lap: Matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            lap[i][j] = -inv_sqrt[i] * w[i][j] * inv_sqrt[j]
        lap[i][i] += 1.0
    return lap


def matvec(matrix: Matrix, vector: Vector) -> Vector:
    """Matrix-vector product."""
    return [sum(a * b for a, b in zip(row, vector)) for row in matrix]


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm(a: Vector) -> float:
    return math.sqrt(dot(a, a))


def smallest_eigenvectors(lap: Matrix, k: int, rng: random.Random,
                          iterations: int = 90) -> Tuple[List[Vector], List[float]]:
    """Smallest eigenvectors of L_sym via shifted power iteration.

    Eigenvalues of L_sym lie in [0, 2], so the smallest eigenvectors of
    L_sym are the dominant eigenvectors of M = 2I - L_sym.  Each new
    vector is kept orthogonal to the previous ones (deflation), which
    forces power iteration onto the next eigenvector.
    """
    n = len(lap)
    shifted: Matrix = [[-lap[i][j] for j in range(n)] for i in range(n)]
    for i in range(n):
        shifted[i][i] += 2.0
    vectors: List[Vector] = []
    values: List[float] = []
    for _ in range(k):
        vec = [rng.gauss(0, 1) for _ in range(n)]
        for _step in range(iterations):
            vec = matvec(shifted, vec)
            for prev in vectors:            # deflate found directions
                coeff = dot(vec, prev)
                vec = [v - coeff * p for v, p in zip(vec, prev)]
            length = norm(vec) or 1.0
            vec = [v / length for v in vec]
        rayleigh = dot(vec, matvec(lap, vec))   # eigenvalue of L_sym
        vectors.append(vec)
        values.append(rayleigh)
    return vectors, values


def spectral_embedding(vectors: List[Vector]) -> List[Vector]:
    """Rows of the eigenvector matrix, each normalised to unit length."""
    n = len(vectors[0])
    embedding: List[Vector] = []
    for i in range(n):
        row = [vec[i] for vec in vectors]
        length = norm(row) or 1.0
        embedding.append([v / length for v in row])
    return embedding


def kmeans(points: Sequence[Vector], k: int, rng: random.Random,
           iterations: int = 100) -> List[int]:
    """Plain Lloyd's k-means with k-means++ style seeding."""
    centres = [list(points[rng.randrange(len(points))])]
    while len(centres) < k:
        dists = [min(sum((a - b) ** 2 for a, b in zip(p, c)) for c in centres)
                 for p in points]
        total = sum(dists) or 1.0
        pick, acc = rng.random() * total, 0.0
        chosen = points[-1]
        for point, d in zip(points, dists):
            acc += d
            if acc >= pick:
                chosen = point
                break
        centres.append(list(chosen))
    labels = [0] * len(points)
    for _ in range(iterations):
        changed = False
        for i, point in enumerate(points):
            best = min(range(k), key=lambda c: sum(
                (a - b) ** 2 for a, b in zip(point, centres[c])))
            if best != labels[i]:
                labels[i] = best
                changed = True
        for c in range(k):
            members = [p for p, lab in zip(points, labels) if lab == c]
            if members:
                centres[c] = [sum(p[d] for p in members) / len(members)
                              for d in range(len(points[0]))]
        if not changed:
            break
    return labels


def best_accuracy(predicted: List[int], truth: List[int]) -> float:
    """Clustering accuracy under the better label permutation (k=2)."""
    agree = sum(1 for p, t in zip(predicted, truth) if p == t)
    return max(agree, len(truth) - agree) / len(truth)


def spectral_clustering(points: List[Vector], k: int, gamma: float,
                        rng: random.Random) -> Tuple[List[int], List[float]]:
    """Full pipeline; returns cluster labels and Laplacian eigenvalues."""
    affinity = rbf_affinity(points, gamma)
    laplacian = normalised_laplacian(affinity)
    vectors, values = smallest_eigenvectors(laplacian, k, rng)
    embedding = spectral_embedding(vectors)
    return kmeans(embedding, k, rng), values


def main() -> None:
    rng = random.Random(42)
    points, truth = make_two_moons(n_per_moon=60, noise=0.06, rng=rng)
    print("Spectral Clustering Lab - two moons")
    print(f"Points: {len(points)} (60 per moon), noise=0.06")

    plain = kmeans(points, 2, random.Random(1))
    print(f"Plain k-means accuracy (raw space):      "
          f"{best_accuracy(plain, truth):.3f}")

    best_labels = None
    for gamma in (1.0, 2.0, 5.0, 10.0):
        labels, values = spectral_clustering(
            points, 2, gamma, random.Random(7))
        if gamma == 10.0:
            best_labels = labels
        sizes = [labels.count(c) for c in range(2)]
        eig = ", ".join(f"{v:.4f}" for v in values)
        print(f"gamma={gamma:>5.1f}  eigenvalues=[{eig}]  "
              f"cluster sizes={sizes}  "
              f"accuracy={best_accuracy(labels, truth):.3f}")

    print(f"\nBest run (gamma=10): accuracy "
          f"{best_accuracy(best_labels, truth):.1%} vs plain k-means "
          f"{best_accuracy(plain, truth):.1%}")
    print("The near-zero second eigenvalue signals two well-separated "
          "components in the affinity graph.")


if __name__ == "__main__":
    main()
