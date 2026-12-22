"""TP1 – SVD et rang faible. Source : cours.gclab.fr/modelisation/tp1-matrice-svd/."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np


def charger_image(fichier=None):
    if fichier is None:
        from matplotlib.cbook import get_sample_data
        fichier = get_sample_data("grace_hopper.jpg", asfileobj=False)
    from PIL import Image
    with Image.open(fichier) as image:
        return np.asarray(image.convert("L"), dtype=float)


def approximation(u, s, vt, k):
    return (u[:, :k] * s[:k]) @ vt[:k, :]


def puissance(m, iterations=10):
    v = np.random.default_rng(0).normal(size=m.shape[1])
    v = v / np.linalg.norm(v)
    for _ in range(iterations):
        v = m.T @ (m @ v)
        norme = np.linalg.norm(v)
        if norme == 0:
            return 0.0
        v /= norme
    return np.linalg.norm(m @ v)


def bruit():
    print("\n5.1 – Rang et spectre")
    rng = np.random.default_rng(0)
    b = rng.normal(size=(200, 3)) @ rng.normal(size=(3, 150))
    c = b + rng.normal(scale=.5, size=b.shape)
    for nom,m in [("B",b),("B + bruit",c)]:
        print(nom, "rang", np.linalg.matrix_rank(m), "spectre", np.linalg.svd(m, compute_uv=False)[:6].round(2))
    s = np.linalg.svd(c, compute_uv=False)
    print("Rapports :", (s[:6]/s[1:7]).round(2))
    # Les trois premières composantes survivent malgré le rang algébrique maximal.
    assert np.linalg.matrix_rank(b) == 3
    assert np.linalg.matrix_rank(c) == 150
    assert s[2] / s[3] > 5


def figures(a,u,s,vt,sortie):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib absent : les graphiques du TP sont a generer apres installation.")
        return
    sortie.mkdir(exist_ok=True)
    fig,axes = plt.subplots(1,5,figsize=(12,3.6))
    for ax,k in zip(axes,[None,1,5,20,100]):
        ax.imshow(a if k is None else approximation(u,s,vt,min(k,len(s))),cmap="gray",vmin=0,vmax=255)
        ax.set_title("Original" if k is None else f"k={k}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(sortie/"reconstructions.png",dpi=140)
    plt.close(fig)
    fig,ax=plt.subplots()
    ax.semilogy(np.arange(1,len(s)+1),s)
    ax.set(xlabel="Indice",ylabel="Valeur singulière",title="Spectre de l’image")
    fig.tight_layout()
    fig.savefig(sortie/"spectre.png",dpi=140)
    plt.close(fig)


def etudier(a, sortie):
    m,n=a.shape
    print("1.1 – Forme, intensités, rang :",a.shape,(a.min(),a.max()),np.linalg.matrix_rank(a))
    t=perf_counter()
    u,s,vt=np.linalg.svd(a,full_matrices=False)
    t_svd=perf_counter()-t
    norme=np.linalg.norm(a)
    energie=(s*s).sum()
    print("\n2.1 – Fraction d’énergie")
    for k in (10,50):
        print(k, (s[:k]**2).sum()/energie)
    print("\n3.1 – Erreur mesurée et théorique")
    for k in (1,5,10,20,50,100,200):
        if k>len(s): continue
        mesure=np.linalg.norm(a-approximation(u,s,vt,k))/norme
        theorie=np.linalg.norm(s[k:])/norme
        print(k, f"{mesure:.4f}", f"{theorie:.4f}")
        assert np.isclose(mesure,theorie,atol=1e-12)
    # Test d'erreur : sur la photo Vt est carrée, la transposition en trop passe.
    if vt.shape[0]==vt.shape[1] and len(s)>=20:
        incorrect=(u[:,:20]*s[:20]) @ vt.T[:20,:]
        print("Erreur V au lieu de Vt :",np.linalg.norm(a-incorrect)/norme)
        print("Erreur correcte :",np.linalg.norm(a-approximation(u,s,vt,20))/norme)
    print("\n4.1 – Coût, puis précision")
    seuil=m*n/(m+n+1)
    print("Seuil réel :",seuil,"premier rang plus coûteux :",int(seuil)+1)
    for cible in (.1,.05,.01):
        k=next(k for k in range(len(s)+1) if np.linalg.norm(s[k:])/norme<cible)
        print(f"Erreur < {cible:.0%} : k={k}, ratio={k*(m+n+1)/(m*n):.3f}")
    print("\n6.1 – Méthode de la puissance")
    for iterations in (1,5,10,50):
        t=perf_counter()
        sigma=puissance(a,iterations)
        duree=perf_counter()-t
        print(iterations,f"écart relatif={abs(sigma-s[0])/s[0]:.2e}, durée={duree:.4f}s")
    print("SVD complète :",round(t_svd,4),"s")
    print("6.2 – Paramètres :",768**2,"contre",2*768*8,"ratio",2*768*8/768**2)
    figures(a,u,s,vt,sortie)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--image",type=Path,help="Fichier image à utiliser au lieu de Grace Hopper")
    parser.add_argument("--demo",action="store_true",help="Teste le code sur une matrice synthétique, sans fichier")
    args=parser.parse_args()
    if args.demo:
        rng=np.random.default_rng(4)
        a=rng.uniform(0,255,(100,80))
        print("MODE DEMO : données synthétiques, résultats différents de la photographie.")
    else:
        a=charger_image(args.image)
    etudier(a,Path(__file__).parent/"graphiques_tp1")
    bruit()


