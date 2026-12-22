"""Analyse du graphe de découvertes : calcul manuel, référence directe et NetworkX."""
import csv
import json
from pathlib import Path
from math import fsum

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "reseau.json").read_text(encoding="utf-8-sig"))
NODES = DATA["nodes"]
IDS = [node[0] for node in NODES]
INDEX = {key: i for i, key in enumerate(IDS)}
N = len(IDS)
EDGES = [(INDEX[a], INDEX[b]) for a, b, _ in DATA["edges"]]


def personalization(theme=None):
    """Distribution de redémarrage uniforme, ou limitée à un thème."""
    v = [float(theme is None or node[2] == theme) for node in NODES]
    total = sum(v)
    if not total:
        raise ValueError("Thème inconnu")
    return [x / total for x in v]


def transition(v, arcs=None):
    """Matrice stochastique par lignes. Un sommet sans sortie suit v."""
    P = [[0.0] * N for _ in range(N)]
    for i, j in (EDGES if arcs is None else arcs):
        P[i][j] += 1
    for i, row in enumerate(P):
        degree = sum(row)
        P[i] = [x / degree for x in row] if degree else v[:]
    return P


def pagerank(alpha=0.85, theme=None, tol=1e-12, max_iter=10000, arcs=None, v=None):
    """Itération p(k+1) = alpha * P.T * p(k) + (1-alpha) * v."""
    if not 0 <= alpha < 1:
        raise ValueError("alpha doit appartenir à [0,1[")
    v = personalization(theme) if v is None else v
    P = transition(v, arcs)
    p = [1 / N] * N
    history = []
    for _ in range(max_iter):
        new = [alpha * fsum(p[i] * P[i][j] for i in range(N))
               + (1-alpha) * v[j] for j in range(N)]
        delta = fsum(abs(a-b) for a, b in zip(new, p))
        history.append(delta)
        p = new
        if delta < tol:
            return p, history
    raise RuntimeError("Convergence non atteinte")


def direct(alpha=0.85, theme=None):
    """Référence indépendante : résolution de (I - alpha P.T)p=(1-alpha)v
    par élimination de Gauss avec pivot partiel. Sans dépendance externe.
    """
    v = personalization(theme)
    P = transition(v)
    M = [[float(i == j) - alpha * P[j][i] for j in range(N)]
         + [(1-alpha)*v[i]] for i in range(N)]
    for k in range(N):
        pivot = max(range(k, N), key=lambda r: abs(M[r][k]))
        M[k], M[pivot] = M[pivot], M[k]
        factor = M[k][k]
        if abs(factor) < 1e-15:
            raise ArithmeticError("Pivot nul")
        M[k] = [x / factor for x in M[k]]
        for r in range(N):
            if r != k:
                factor = M[r][k]
                M[r] = [x - factor*y for x,y in zip(M[r], M[k])]
    return [row[-1] for row in M]


def reference_numpy(alpha=0.85, theme=None):
    import numpy as np
    v = personalization(theme)
    P = np.array(transition(v))
    return np.linalg.solve(np.eye(N) - alpha * P.T, (1-alpha) * np.array(v))


def reference_networkx(alpha=0.85, theme=None):
    import networkx as nx
    graph = nx.DiGraph()
    graph.add_nodes_from(IDS)
    graph.add_edges_from((IDS[a], IDS[b]) for a,b in EDGES)
    v = dict(zip(IDS, personalization(theme)))
    p = nx.pagerank(graph, alpha=alpha, personalization=v,
                    dangling=v, tol=1e-13, max_iter=10000)
    return [p[key] for key in IDS]


def order(scores):
    return sorted(range(N), key=lambda i: (-scores[i], IDS[i]))


def main():
    out = ROOT / "resultats"
    out.mkdir(exist_ok=True)
    with (out / "sensibilite.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["alpha", "theme", "iterations", "ecart_L1_direct", "ecart_L1_numpy", "ecart_L1_networkx", "top_5"])
        for alpha in (0, 0.5, 0.85, 0.95, 0.99):
            for theme in (None, 0, 1, 2, 3):
                p, hist = pagerank(alpha, theme)
                ref = direct(alpha, theme)
                err = fsum(abs(a-b) for a, b in zip(p, ref))
                try:
                    err_np = fsum(abs(a-b) for a,b in zip(p,reference_numpy(alpha,theme)))
                except ImportError:
                    err_np = "non installé"
                try:
                    ref_nx = reference_networkx(alpha, theme)
                    err_nx = fsum(abs(a-b) for a,b in zip(p, ref_nx))
                except ImportError:
                    err_nx = "non installé"
                writer.writerow([alpha, "uniforme" if theme is None else DATA["themes"][theme],
                                 len(hist), err, err_np, err_nx, ", ".join(NODES[i][1] for i in order(p)[:5])])
    p, hist = pagerank()
    with (out / "classement.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["rang", "id", "decouverte", "score", "entrees", "sorties", "essentiel_final"])
        for k, i in enumerate(order(p), 1):
            writer.writerow([k, IDS[i], NODES[i][1], p[i], sum(b==i for a,b in EDGES),
                             sum(a==i for a,b in EDGES), IDS[i] in DATA["required"]])
    with (out / "convergence.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["iteration", "ecart_L1"])
        writer.writerows(enumerate(hist, 1))
    print(f"{N} sommets, {len(EDGES)} arcs ; {len(hist)} iterations a alpha=0.85")
    for i in order(p)[:8]:
        print(f"{NODES[i][1]:32} {p[i]:.6f}")
    print("Ecart L1 reference directe :", fsum(abs(a-b) for a,b in zip(p,direct())))
    try:
        print("Ecart L1 NumPy :", fsum(abs(a-b) for a,b in zip(p,reference_numpy())))
    except ImportError:
        print("NumPy absent.")
    try:
        print("Ecart L1 NetworkX :", fsum(abs(a-b) for a,b in zip(p,reference_networkx())))
    except ImportError:
        print("NetworkX absent : comparaison externe a lancer apres installation.")
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for alpha in (.5,.85,.95,.99):
        _, h = pagerank(alpha)
        ax.semilogy(range(1,len(h)+1), [max(d,1e-17) for d in h], label=f"α={alpha}")
    ax.set(xlabel="Itération", ylabel="Écart L1", title="Convergence selon le facteur d’amortissement")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()



