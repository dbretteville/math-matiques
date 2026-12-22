"""Expériences supplémentaires : prérequis, exploration, sensibilité du graphe."""
import csv
import json
import random
from math import fsum, log10
from statistics import mean, median
from html import escape
from analyse import ROOT, NODES, IDS, INDEX, N, EDGES, pagerank, order

OUT = ROOT / "resultats"

# Hypothèses pédagogiques : il faut acquérir ces connaissances avant le sommet.
# Les joueurs réels peuvent découvrir les lieux dans un ordre différent.
PRE = {
    "towers": ["forge"],
    "project": ["towers"],
    "core": ["project"],
    "jelly": ["feldspar"],
    "tracking": ["observatory", "jelly"],
    "coords": ["tracking"],
    "feldspar": ["seed"],
    "grave": ["pod"],
    "vessel": ["grave", "fossil"],
    "moon": ["photo", "dark", "pole"],
    "solanum": ["moon"],
    "eye": ["core", "coords", "vessel"]
}
GOAL = "eye"


def ancestors(goal):
    """Ensemble transitif des prérequis du but, but compris."""
    seen = set()
    def visit(node):
        if node not in seen:
            seen.add(node)
            for parent in PRE.get(node, []):
                visit(parent)
    visit(goal)
    return seen


def goal_rank(alpha=0.85):
    # Remonter du but vers les connaissances nécessaires. Redémarrage au but.
    arcs = [(INDEX[node], INDEX[parent]) for node, parents in PRE.items()
            for parent in parents]
    restart = [float(node == GOAL) for node in IDS]
    return pagerank(alpha, arcs=arcs, v=restart)


def play(scores, seed):
    """Une exploration abstraite : choisir une découverte accessible (coût 1).
    scores=None : stratégie uniformément aléatoire.
    Les égalités de score sont aussi départagées aléatoirement.
    """
    rng = random.Random(seed)
    found = set()
    route = []
    while GOAL not in found:
        available = [node for node in IDS if node not in found
                     and all(p in found for p in PRE.get(node, []))]
        if not available:
            raise RuntimeError("Objectif bloqué : vérifier les prérequis")
        if scores is None:
            chosen = rng.choice(available)
        else:
            best = max(scores[INDEX[node]] for node in available)
            candidates = [node for node in available
                          if abs(scores[INDEX[node]] - best) < 1e-12]
            chosen = rng.choice(candidates)
        route.append(chosen)
        found.add(chosen)
    return route


def save_csv(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as file:
        w = csv.writer(file, delimiter=";")
        w.writerow(header)
        w.writerows(rows)


def sensitivity():
    """Retirer un seul lien à la fois, sans retirer le sommet."""
    base, _ = pagerank()
    base_ranks = {i: rank + 1 for rank, i in enumerate(order(base))}
    observations = []
    for edge in EDGES:
        arcs = [a for a in EDGES if a != edge]
        p, _ = pagerank(arcs=arcs)
        ranks = {i: rank + 1 for rank, i in enumerate(order(p))}
        a,b = edge
        observations.append((NODES[a][1], NODES[b][1],
                             fsum(abs(x-y) for x,y in zip(p,base)),
                             p[INDEX[GOAL]]-base[INDEX[GOAL]],
                             max(abs(ranks[i]-base_ranks[i]) for i in range(N))))
    return sorted(observations, key=lambda row: -row[2])


# Petits graphiques SVG indépendants de Matplotlib : lisibles sans installation.
def svg_start(w, h, title, subtitle):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<text x="30" y="34" font-family="Arial" font-size="21" font-weight="bold" fill="#17283c">{escape(title)}</text>',
            f'<text x="30" y="56" font-family="Arial" font-size="12" fill="#526578">{escape(subtitle)}</text>']


def svg_text(x, y, text, size=12, anchor="start"):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Arial" font-size="{size}" fill="#24374a">{escape(str(text))}</text>'


def svg_finish(parts, name):
    (OUT / name).write_text("\n".join(parts + ["</svg>"]), encoding="utf-8")


def convergence_plot():
    curves = [(a, pagerank(a)[1]) for a in (0.5, 0.85, 0.95, 0.99)]
    max_k = max(len(h) for _,h in curves)
    left, right, top, bottom = 72, 735, 92, 370
    def x(k): return left + (right-left)*k/max_k
    def y(d): return bottom - (bottom-top)*(log10(max(d,1e-13))+13)/13
    parts = svg_start(780, 430, "Convergence de PageRank", "Écart L1 entre deux itérations · échelle logarithmique")
    for e in (0,-3,-6,-9,-12):
        yy=y(10**e)
        parts.append(f'<line x1="{left}" y1="{yy}" x2="{right}" y2="{yy}" stroke="#d7dfe7"/>')
        parts.append(svg_text(left-9, yy+4, f"10^{e}", anchor="end"))
    for k in range(0,max_k+1,20):
        xx=x(k)
        parts.append(svg_text(xx,bottom+17,k,anchor="middle"))
    parts.append(svg_text((left+right)//2,410,"Itération",anchor="middle"))
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#8da0b2"/>')
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#8da0b2"/>')
    colors=["#2474a0","#d98a22","#4a956a","#a05ca1"]
    for i,((a,h),color) in enumerate(zip(curves,colors)):
        points=" ".join(f"{x(k):.2f},{y(d):.2f}" for k,d in enumerate(h,1))
        parts.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.5" fill="none"/>')
        xx=165+i*132
        parts.append(f'<line x1="{xx}" y1="76" x2="{xx+20}" y2="76" stroke="{color}" stroke-width="3"/>')
        parts.append(svg_text(xx+25,80,f"α = {a}"))
    svg_finish(parts,"convergence.svg")


def bar_plot(name, title, subtitle, rows, maximum, unit="", fmt=".2f"):
    height=112 + len(rows)*44
    parts=svg_start(800,height,title,subtitle)
    left,width=305,420
    for i,(label,value) in enumerate(rows):
        yy=82+i*44
        parts.append(svg_text(left-10,yy+16,label,anchor="end"))
        parts.append(f'<rect x="{left}" y="{yy}" width="{width}" height="22" rx="3" fill="#e9eef3"/>')
        parts.append(f'<rect x="{left}" y="{yy}" width="{width*value/maximum:.2f}" height="22" rx="3" fill="#347ca5"/>')
        parts.append(svg_text(left+width+8,yy+16,format(value,fmt)+unit))
    svg_finish(parts,name)


def main():
    OUT.mkdir(exist_ok=True)
    classical,_=pagerank()
    guided,_=goal_rank()
    required=ancestors(GOAL)
    save_csv("prerequis.csv",["decouverte","prerequis_ET","necessaire_dans_le_modele"],
             [(node,", ".join(PRE.get(node,[])),node in required) for node in IDS])
    save_csv("classement_compare.csv",["id","decouverte","PageRank","PageRank_oriente_but","necessaire"],
             [(node,NODES[i][1],classical[i],guided[i],node in required) for i,node in enumerate(IDS)])
    strategies=[("Aléatoire",None),("PageRank classique",classical),("PageRank orienté but",guided)]
    summary=[]
    all_routes=[]
    for label,scores in strategies:
        routes=[play(scores,seed) for seed in range(1000)]
        lengths=[len(r) for r in routes]
        bonus=[len(set(r)-required) for r in routes]
        summary.append((label,mean(lengths),median(lengths),min(lengths),max(lengths),
                        sum(n==len(required) for n in lengths)/len(lengths),mean(bonus)))
        all_routes.extend((label,seed,len(r),",".join(r)) for seed,r in enumerate(routes))
    save_csv("exploration_resume.csv",["strategie","moyenne","mediane","min","max","part_minimum","facultatives_moyenne"],summary)
    save_csv("exploration_detail.csv",["strategie","graine","etapes","ordre_ids"],all_routes)
    ablations=sensitivity()
    save_csv("suppression_liens.csv",["source","cible","ecart_L1","variation_score_but","ecart_rang_max"],ablations)
    convergence_plot()
    bar_plot("exploration.svg","Comparer les stratégies d’exploration",
             f"1 000 simulations par stratégie · minimum théorique : {len(required)} découvertes",
             [(r[0],r[1]) for r in summary],N,"","0.1f")
    bar_plot("suppression_liens.svg","Les liens les plus influents","Écart L1 après suppression d’un seul arc · cinq premiers",
             [(a+" → "+b,v) for a,b,v,_,_ in ablations[:5]],max(r[2] for r in ablations),"",".3f")
    bar_plot("classement.svg","PageRank classique : les cinq premiers","Score stationnaire (pourcentage)",
             [(NODES[i][1],100*classical[i]) for i in order(classical)[:5]],100*max(classical)," %",".2f")
    print("Minimum :",len(required))
    for row in summary:
        print(row)
    for row in ablations[:5]:
        print(row)
    print("Scores non nuls de la variante :",sum(x>1e-10 for x in guided))


if __name__=="__main__":
    main()

