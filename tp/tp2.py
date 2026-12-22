"""TP2 – Marches aléatoires et bigrammes. Source : cours.gclab.fr/modelisation/tp2-marche-aleatoire/."""
import unicodedata
from pathlib import Path
import numpy as np

PAGES = ["accueil","cours","tp","exos","biblio","contact","plan"]
# Graphe donné dans le sujet, liste d'adjacence.
LIENS = {
    "accueil":["cours","tp","plan"],
    "cours":["tp","exos"],
    "tp":["exos","accueil"],
    "exos":["tp"],
    "biblio":["cours","accueil"],
    "contact":["accueil"],
    "plan":["accueil","cours","tp","biblio","contact"]
}
INDEX = {nom:i for i,nom in enumerate(PAGES)}
A = np.zeros((7,7))
for source,destinations in LIENS.items():
    for cible in destinations:
        A[INDEX[source],INDEX[cible]]=1


def transition(a):
    s=a.sum(axis=1,keepdims=True)
    return np.divide(a,s,out=np.zeros_like(a,dtype=float),where=s>0)


def pagerank(p,d=.85,iterations=1000,tol=1e-12):
    n=len(p)
    v=np.full(n,1/n)
    # Redistribution explicite pour les lignes vides.
    p=p.copy()
    p[p.sum(axis=1)==0]=1/n
    for i in range(iterations):
        suivant=d*(v @ p)+(1-d)/n
        if np.max(abs(suivant-v))<tol:
            return suivant,i+1
        v=suivant
    return v,iterations


def graphe():
    p=transition(A)
    uniforme=np.full(7,1/7)
    print("1.1 – Somme lignes",p.sum(axis=1),"colonnes",p.sum(axis=0).round(3))
    assert np.allclose(p.sum(axis=1),1)
    depart=np.zeros(7)
    depart[INDEX["contact"]]=1
    print("\n2.1 – Positions")
    for n in (1,2,5,10,30):
        print(n,(depart@np.linalg.matrix_power(p,n)).round(4))
    a=depart@np.linalg.matrix_power(p,30)
    b=uniforme@np.linalg.matrix_power(p,30)
    print("Uniforme",b.round(4),"écart max",np.max(abs(a-b)))
    print("\n2.2 – Puits")
    ap=A.copy()
    ap[INDEX["contact"]]=0
    pp=transition(ap)
    for n in (0,1,5,10,30,100):
        print(n,(uniforme@np.linalg.matrix_power(pp,n)).sum())
    corrige,_=pagerank(pp)
    assert np.isclose(corrige.sum(),1)
    print("Masse avec redistribution :",corrige.sum())
    r,it=pagerank(p)
    print("\n3.1 – Classement",it,"itérations")
    for i in np.argsort(-r):
        print(PAGES[i],round(r[i],4))
    print("Écart tp - accueil :",r[INDEX["tp"]]-r[INDEX["accueil"]])
    print("Nombre de citations :",A.sum(axis=0))
    print("\n3.2 – Amortissement")
    for d in (.5,.85,.99):
        scores,n=pagerank(p,d)
        print(d,n,"contraste",np.ptp(scores))
    # Contre-exemple demandé : une normalisation par colonnes produit un faux résultat.
    faux=A/A.sum(axis=0,keepdims=True)
    scores,_=pagerank(faux)
    print("Lignes stochastiques si normalisation colonnes :",np.allclose(faux.sum(axis=1),1))
    print("Masse fausse :",scores.sum(),"; ordre :",[PAGES[i] for i in np.argsort(-scores)])
    try:
        import scipy
        import networkx as nx
    except ImportError:
        print("Comparaison NetworkX non exécutée : installer networkx et scipy.")
    else:
        g=nx.DiGraph()
        g.add_nodes_from(PAGES)
        g.add_edges_from((a,b) for a,bs in LIENS.items() for b in bs)
        ref=nx.pagerank(g,alpha=.85,tol=1e-12)
        erreur=max(abs(ref[nom]-r[i]) for i,nom in enumerate(PAGES))
        print("Écart NetworkX :",erreur)
        assert erreur<1e-9


# Corpus de Jean de La Fontaine (domaine public), version normalisée du sujet.
CORPUS = """Maitre Corbeau, sur un arbre perche, tenait en son bec un fromage.
Maitre Renard, par l'odeur alleche, lui tint a peu pres ce langage :
He ! bonjour, Monsieur du Corbeau. Que vous etes joli ! que vous me semblez beau !
Sans mentir, si votre ramage se rapporte a votre plumage,
vous etes le Phenix des hotes de ces bois. A ces mots le Corbeau ne se sent pas de joie ;
et pour montrer sa belle voix, il ouvre un large bec, laisse tomber sa proie.
Le Renard s'en saisit, et dit : Mon bon Monsieur, apprenez que tout flatteur
vit aux depens de celui qui l'ecoute : cette lecon vaut bien un fromage, sans doute.
Le Corbeau, honteux et confus, jura, mais un peu tard, qu'on ne l'y prendrait plus.
La Cigale, ayant chante tout l'ete, se trouva fort depourvue quand la bise fut venue :
pas un seul petit morceau de mouche ou de vermisseau.
Elle alla crier famine chez la Fourmi sa voisine,
la priant de lui preter quelque grain pour subsister jusqu'a la saison nouvelle.
Je vous paierai, lui dit-elle, avant l'aout, foi d'animal, interet et principal.
La Fourmi n'est pas preteuse : c'est la son moindre defaut.
Que faisiez-vous au temps chaud ? dit-elle a cette emprunteuse.
Nuit et jour a tout venant je chantais, ne vous deplaise.
Vous chantiez ? j'en suis fort aise. Eh bien ! dansez maintenant."""


def nettoyer(texte):
    lettres=unicodedata.normalize("NFD",texte.lower())
    lettres="".join(c for c in lettres if not unicodedata.combining(c))
    return " ".join("".join(c if "a"<=c<="z" else " " for c in lettres).split())


TEXTE=nettoyer(CORPUS)
ALPHABET=sorted(set(TEXTE))
POSITION={c:i for i,c in enumerate(ALPHABET)}
COMPTES=np.zeros((len(ALPHABET),len(ALPHABET)))
for a,b in zip(TEXTE,TEXTE[1:]):
    COMPTES[POSITION[a],POSITION[b]]+=1
M=transition(COMPTES)


def generer(temperature=1, longueur=120, graine=0):
    if temperature<=0:
        raise ValueError("La température doit être positive")
    rng=np.random.default_rng(graine)
    resultat=[" "]
    for _ in range(longueur-1):
        p=M[POSITION[resultat[-1]]]
        if p.sum()==0:
            resultat.append(" ")
            continue
        p=p**(1/temperature)
        p=p/p.sum()
        resultat.append(ALPHABET[rng.choice(len(ALPHABET),p=p)])
    return "".join(resultat)


def entropie(p):
    p=p[p>0]
    return -np.sum(p*np.log2(p))


def texte():
    print("\n4.1 – Bigrammes")
    print("alphabet :",repr("".join(ALPHABET)),"longueur :",len(TEXTE))
    print("transitions :",int(COMPTES.sum()),"cases remplies :",np.count_nonzero(COMPTES),"/",COMPTES.size)
    for c in ("q","u"," "):
        l=M[POSITION[c]]
        print(repr(c),[(ALPHABET[i],round(l[i],3)) for i in np.argsort(-l)[:3]])
    print("\n5.1 – Températures")
    for t in (.3,1,3):
        print(t,repr(generer(t)))
    print("\n5.2 – Entropies")
    freq=COMPTES.sum(axis=1)/COMPTES.sum()
    h0=np.log2(len(ALPHABET))
    h1=entropie(freq)
    h2=sum(fr*entropie(l) for fr,l in zip(freq,M))
    print("Uniforme",h0,"marginale",h1,"conditionnelle",h2,"gain",h1-h2)
    assert h2<=h1<=h0
    assert np.isclose(M[POSITION["q"],POSITION["u"]],1)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        # Version SVG simple de la même matrice quand Matplotlib est absent.
        lignes=['<svg xmlns="http://www.w3.org/2000/svg" width="680" height="680" viewBox="0 0 680 680">',
                '<rect width="100%" height="100%" fill="white"/>',
                '<text x="50" y="27" font-family="Arial" font-size="17">Matrice des probabilités de bigrammes</text>']
        for i,c in enumerate(ALPHABET):
            c="·" if c==" " else c
            lignes.append(f'<text x="{57+22*i}" y="48" font-size="12" text-anchor="middle">{c}</text>')
            lignes.append(f'<text x="37" y="{64+22*i}" font-size="12" text-anchor="middle">{c}</text>')
        for i,row in enumerate(M):
            for j,v in enumerate(row):
                r=round(246-200*v)
                g=round(249-122*v)
                b=round(250-60*v)
                lignes.append(f'<rect x="{46+22*j}" y="{52+22*i}" width="20" height="20" fill="rgb({r},{g},{b})"/>')
        lignes.append('<text x="46" y="635" font-size="12">Couleur foncée = probabilité élevée ; point = espace.</text></svg>')
        (Path(__file__).parent/"matrice_bigrammes.svg").write_text("\n".join(lignes),encoding="utf-8")
        print("Matplotlib absent : version SVG générée.")
    else:
        fig,ax=plt.subplots(figsize=(7,6))
        image=ax.imshow(M,cmap="viridis")
        ax.set_xticks(range(len(ALPHABET)),ALPHABET)
        ax.set_yticks(range(len(ALPHABET)),ALPHABET)
        ax.set(xlabel="Caractère suivant",ylabel="Caractère courant")
        fig.colorbar(image,ax=ax)
        fig.tight_layout()
        fig.savefig(Path(__file__).parent/"matrice_bigrammes.png",dpi=140)
        plt.close(fig)


if __name__=="__main__":
    graphe()
    texte()


