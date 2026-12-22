"""TP3 – Dérivation, gradient et bifurcations. Source : cours.gclab.fr/modelisation/tp3-gradient-bifurcation/."""
import math
from pathlib import Path
import numpy as np


def f(x):
    return math.exp(math.sin(x))


def differences():
    x=1.5
    exact=math.cos(x)*f(x)
    avant=lambda h:(f(x+h)-f(x))/h
    centre=lambda h:(f(x+h)-f(x-h))/(2*h)
    erreur=lambda d:abs(d-exact)/abs(exact)
    print("1.1 – Dérivation numérique")
    for k in range(1,17):
        h=10.**(-k)
        print(k,f"{erreur(avant(h)):.3e}",f"{erreur(centre(h)):.3e}")
    for nom,formule,intervalle in [("avant",avant,(6,11)),("centrée",centre,(3,9))]:
        candidats=10**(-np.arange(*intervalle,.05))
        h=min(candidats,key=lambda t:erreur(formule(t)))
        print(nom,h,erreur(formule(h)))
    eps=np.finfo(float).eps
    print("Ordres théoriques :",eps**.5,eps**(1/3))
    return exact


class Dual:
    def __init__(self,valeur,derivee=0.):
        self.valeur=valeur
        self.derivee=derivee

    @staticmethod
    def convertir(x):
        return x if isinstance(x,Dual) else Dual(x)

    def __add__(self,x):
        x=self.convertir(x)
        return Dual(self.valeur+x.valeur,self.derivee+x.derivee)

    __radd__=__add__

    def __neg__(self):
        return Dual(-self.valeur,-self.derivee)

    def __sub__(self,x):
        return self+(-self.convertir(x))

    def __rsub__(self,x):
        return self.convertir(x)+(-self)

    def __mul__(self,x):
        x=self.convertir(x)
        return Dual(self.valeur*x.valeur,self.valeur*x.derivee+self.derivee*x.valeur)

    __rmul__=__mul__

    def __pow__(self,n):
        if n==0:
            return Dual(1.)
        return Dual(self.valeur**n,n*self.valeur**(n-1)*self.derivee)

    def __truediv__(self,x):
        x=self.convertir(x)
        return Dual(self.valeur/x.valeur,(self.derivee*x.valeur-self.valeur*x.derivee)/(x.valeur**2))

    def __rtruediv__(self,x):
        return self.convertir(x)/self


def sin(x):
    x=Dual.convertir(x)
    return Dual(math.sin(x.valeur),math.cos(x.valeur)*x.derivee)


def exp(x):
    x=Dual.convertir(x)
    e=math.exp(x.valeur)
    return Dual(e,e*x.derivee)


def verif_duaux(exact):
    print("\n2.1 – Dual et dérivée exacte")
    resultat=exp(sin(Dual(1.5,1.)))
    print(resultat.valeur,resultat.derivee,"égalité exacte",resultat.derivee==exact)
    print("2.2 – Quotient")
    x=Dual(2.,1.)
    t=sin(x)/x
    deriv=math.cos(2)/2-math.sin(2)/4
    print(t.valeur,t.derivee,"écart",abs(t.derivee-deriv))
    assert math.isclose(t.derivee,deriv,abs_tol=1e-15)
    assert math.isclose((1/x).derivee,-.25)


def rosenbrock(v):
    x,y=v
    return (1-x)**2+100*(y-x*x)**2


def gradient(fonction,v):
    return np.array([fonction([Dual(x,float(i==j)) for j,x in enumerate(v)]).derivee
                     for i in range(len(v))])


def analytique(v):
    x,y=v
    return np.array([2*(x-1)-400*x*(y-x*x),200*(y-x*x)])


def descente(fonction,depart,pas,iterations):
    v=np.asarray(depart,dtype=float)
    traj=[v.copy()]
    with np.errstate(over="ignore",invalid="ignore"):
        for _ in range(iterations):
            v=v-pas*gradient(fonction,v)
            traj.append(v.copy())
            if not np.all(np.isfinite(v)) or np.linalg.norm(v)>1e100:
                break
    return np.array(traj)


def rosen():
    point=np.array([-1.2,1.])
    print("\n3.1 – Gradient automatique",gradient(rosenbrock,point),"analytique",analytique(point))
    assert np.allclose(gradient(rosenbrock,point),analytique(point),atol=1e-12)
    print("3.2 – Descente")
    for pas in (1e-4,1e-3,2e-3,3e-3):
        t=descente(rosenbrock,point,pas,5000)
        print(pas,len(t)-1,rosenbrock(t[-1]),t[-1])
    try:
        from scipy.optimize import minimize
    except ImportError:
        print("Comparaison BFGS à exécuter : SciPy absent.")
    else:
        sol=minimize(rosenbrock,point,method="BFGS",jac=lambda v:gradient(rosenbrock,v))
        print("BFGS :",sol.nit,"itérations",sol.nfev,"évaluations",sol.fun,sol.x)
    # Test d'échec : un pas arbitraire n'est pas sûr pour toutes les courbures.
    t=descente(rosenbrock,point,.01,6)
    with np.errstate(over="ignore",invalid="ignore"):
        print("Pas 0.01 sur Rosenbrock :",[rosenbrock(v) for v in t])
    quad=lambda v:(v[0]**2+v[1]**2)/2
    print("Même pas sur la quadratique :",np.linalg.norm(descente(quad,[1.,1.],.01,2000)[-1]))


def norme_quad(c,eta,n=200):
    # Mise à jour diagonale exacte répétée.
    v=np.ones(2)
    for _ in range(n):
        v*=np.array([1-eta,1-eta*c])
    return np.linalg.norm(v)


def seuils():
    print("\n4.1 – Fraction du pas critique")
    for c in (1.,30.):
        L=max(1,c)
        for fraction in (.5,1,1.9,2,2.05):
            eta=fraction/L
            print(c,fraction,norme_quad(c,eta),[1-eta,1-eta*c])
    print("4.2 – Conditionnement")
    for c in (1,10,19,30,100):
        eta=1.9/c
        print(c,norme_quad(c,eta),"facteurs",1-eta,1-eta*c)


def iterer(eta,x=.37,transitoire=20000,garder=200):
    valeurs=[]
    for i in range(transitoire+garder):
        x=(1-eta)*x+eta*x*x
        if not math.isfinite(x) or abs(x)>1e8:
            return None
        if i>=transitoire:
            valeurs.append(x)
    return np.array(valeurs)


def diagramme():
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        # Figure vectorielle de secours.
        etas=np.linspace(1.5,3,420)
        x=np.full(etas.shape,.37)
        lignes=['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="480" viewBox="0 0 800 480">',
                '<rect width="100%" height="100%" fill="white"/>',
                '<text x="45" y="26" font-family="Arial" font-size="19">Diagramme de bifurcations</text>',
                '<path d="M75 48 V420 H765" fill="none" stroke="#64748b"/>']
        for val in (1.5,2,2.5,3):
            px=75+(val-1.5)*460
            lignes.append(f'<text x="{px}" y="438" font-size="12" text-anchor="middle">{val}</text>')
        for val in (-.6,-.3,0,.3,.6):
            py=420-(val+.6)*300
            lignes.append(f'<text x="66" y="{py+4}" font-size="12" text-anchor="end">{val}</text>')
        for k in range(1580):
            x=(1-etas)*x+etas*x*x
            if k>=1500:
                for eta,v in zip(etas,x):
                    if -.6<=v<=.64:
                        px=75+(eta-1.5)*460
                        py=420-(v+.6)*300
                        lignes.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r=".65" fill="#32658b" fill-opacity=".4"/>')
        lignes.append('<text x="420" y="462" text-anchor="middle" font-size="13">Pas</text></svg>')
        (Path(__file__).parent/"bifurcations.svg").write_text("\n".join(lignes),encoding="utf-8")
        print("Matplotlib absent : version SVG générée.")
        return
    etas=np.linspace(1.5,3,600)
    x=np.full(etas.shape,.37)
    xs=[]
    for i in range(1580):
        with np.errstate(over="ignore",invalid="ignore"):
            x=(1-etas)*x+etas*x*x
            x=np.where(abs(x)>1e3,np.nan,x)
        if i>=1500:
            xs.append(x.copy())
    fig,ax=plt.subplots(figsize=(9,5))
    ax.scatter(np.tile(etas,len(xs)),np.concatenate(xs),s=.4,c="#2d6483")
    ax.set(xlabel="Pas",ylabel="Valeurs visitées",title="Bifurcations de la descente de gradient")
    fig.tight_layout()
    fig.savefig(Path(__file__).parent/"bifurcations.png",dpi=150)
    plt.close(fig)


def bifurcations():
    print("\n5.1 – Nombre de valeurs après transitoire")
    for eta in (1.99,2.,2.01,2.449,2.45,2.55,2.56,2.569,2.57,2.8,3.,3.0001):
        v=iterer(eta)
        print(eta,"diverge" if v is None else len(np.unique(v.round(8))))
    print("Départ exceptionnel :")
    for depart in (.37,.4,.41):
        v=iterer(2.5,depart)
        print(depart,"diverge" if v is None else len(np.unique(v.round(8))))
    print("5.2 – Changement de variable logistique")
    for eta in (1.5,2.3,2.8):
        r=1+eta
        a=-r/eta
        u=.37
        x=a*u+1
        erreurs=[]
        for _ in range(50):
            u=r*u*(1-u)
            x=(1-eta)*x+eta*x*x
            erreurs.append(abs(x-(a*u+1)))
        print(eta,max(erreurs))
    diagramme()


if __name__=="__main__":
    verif_duaux(differences())
    rosen()
    seuils()
    bifurcations()


