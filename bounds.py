"""Independent global bounds for the small, positive DMCs of thesis §4.5.5."""
import heapq
from itertools import combinations, count, product

import numpy as np
from scipy.special import xlogy

LN2 = np.log(2.0)


def mutual_information(inputs, channel):
    """I(X;Y) in bits for one or several input distributions."""
    outputs = inputs @ channel
    return (inputs @ xlogy(channel, channel).sum(axis=1)
            - xlogy(outputs, outputs).sum(axis=-1)) / LN2


def true_branches(inputs, channel, good, probability):
    """Use the actual conditional channels, independently of MINE scores."""
    valid = channel * good / probability
    erased = channel * (1 - good) / (1 - probability)
    return mutual_information(inputs, valid), mutual_information(inputs, erased)


def vertices(channel, probability):
    """At a vertex at most rank(V) coordinates of W(g|y) are free."""
    rows, columns = channel.shape
    assert np.linalg.matrix_rank(channel) == rows
    found = []
    for free in combinations(range(columns), rows):
        basis = channel[:, free]
        if np.linalg.matrix_rank(basis) < rows:
            continue
        fixed = sorted(set(range(columns)) - set(free))
        for bits in product([0., 1.], repeat=len(fixed)):
            good = np.zeros(columns)
            good[fixed] = bits
            good[list(free)] = np.linalg.solve(basis, probability - channel @ good)
            if good.min() >= -1e-12 and good.max() <= 1 + 1e-12:
                good = good.clip(0, 1)
                if not any(np.max(abs(good - old)) < 1e-11 for old in found):
                    found.append(good)
    return found


def global_bound(channel, probability, tolerance=1e-8):
    """Longest-edge simplex bisection with concave tangent/chord upper bounds."""
    candidates = vertices(channel, probability)
    queue = []
    serial = count()
    best = -np.inf
    witness = None

    def add(simplex, good):
        nonlocal best, witness
        ig, ie = true_branches(simplex, channel, good, probability)
        values = ig - ie
        index = values.argmax()
        if values[index] > best:
            best = float(values[index])
            witness = (simplex[index].copy(), good)
        # I_g tangent at the barycenter minus I_e chord is affine.
        # Its excess at vertex q is KL(q V_g || center V_g).
        outputs = simplex @ (channel * good / probability)
        center = outputs.mean(axis=0)
        keep = center > 0
        outputs = outputs[:, keep]
        divergences = xlogy(outputs, outputs / center[keep]).sum(axis=1) / LN2
        upper = float(np.max(values + divergences)) + 1e-12
        heapq.heappush(queue, (-upper, next(serial), simplex, good))

    for good in candidates:
        add(np.eye(len(channel)), good)
    while -queue[0][0] - best > tolerance:
        _, _, simplex, good = heapq.heappop(queue)
        distances = np.sum((simplex[:, None] - simplex[None, :]) ** 2, axis=2)
        i, j = np.unravel_index(distances.argmax(), distances.shape)
        middle = (simplex[i] + simplex[j]) / 2
        for endpoint in (i, j):
            child = simplex.copy()
            child[endpoint] = middle
            add(child, good)
    return dict(lower_bit=best, upper_bit=-queue[0][0], vertices=len(candidates),
                P_X=witness[0].tolist(), W_good=witness[1].tolist())
