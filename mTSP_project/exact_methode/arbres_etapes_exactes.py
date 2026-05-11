import argparse
import os
import textwrap
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "results" / "arbres_etapes"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


EXACT_STEP_TREES = {
    "PLNE": {
        "title": "Arbre d'etapes - PLNE",
        "subtitle": "Modele mathematique resolu par CBC",
        "color": "#2563eb",
        "steps": [
            (
                "Donnees",
                "Depot FST, hackathons, nombre d'etudiants, matrice des distances c[i][j].",
            ),
            (
                "Variables",
                "x[i,j,k] choisit les arcs, y[j,k] affecte les hackathons, u[i,k] ordonne les visites.",
            ),
            (
                "Objectif",
                "Minimiser la somme des distances parcourues par tous les etudiants.",
            ),
            (
                "Contraintes",
                "Un seul visiteur par hackathon, depart/retour au depot, flux conserve, equilibrage 1 a 3.",
            ),
            (
                "MTZ",
                "Les variables u eliminent les sous-tournees separees du depot.",
            ),
            (
                "Solveur",
                "CBC explore le modele, coupe les solutions impossibles et prouve l'optimalite.",
            ),
            (
                "Lecture",
                "Les arcs avec x=1 sont chaines pour reconstruire chaque tournee.",
            ),
            (
                "Sorties",
                "Texte resultat, graphe solution, evolution solveur, arbre explicatif.",
            ),
        ],
    },
    "DP": {
        "title": "Arbre d'etapes - Programmation dynamique",
        "subtitle": "Partition optimale des hackathons entre etudiants",
        "color": "#15803d",
        "steps": [
            (
                "Sous-ensembles",
                "Generer tous les groupes faisables de 1 a 3 hackathons.",
            ),
            (
                "Tournee locale",
                "Pour chaque groupe, tester les permutations et garder le meilleur circuit FST -> groupe -> FST.",
            ),
            (
                "Etat DP",
                "DP(k,S) represente le meilleur cout apres k etudiants et l'ensemble S deja affecte.",
            ),
            (
                "Transition",
                "Ajouter un groupe A non visite : DP(k,S union A) = min(DP(k-1,S) + cout(A)).",
            ),
            (
                "Faisabilite",
                "Verifier qu'il reste assez de hackathons pour les etudiants restants.",
            ),
            (
                "Parent",
                "Memoriser le groupe qui ameliore chaque etat pour reconstruire la solution.",
            ),
            (
                "Backtracking",
                "Revenir depuis DP(m,Tous) pour obtenir les tournees finales.",
            ),
            (
                "Sorties",
                "Graphe solution, arbre DP, journal detaille des transitions.",
            ),
        ],
    },
    "BB": {
        "title": "Arbre d'etapes - Branch and Bound",
        "subtitle": "Relaxations lineaires et branchements binaires",
        "color": "#7c3aed",
        "steps": [
            (
                "Racine",
                "Construire la relaxation lineaire du modele mTSP sans imposer toutes les integrites.",
            ),
            (
                "Borne",
                "Resoudre la relaxation : son cout est une borne inferieure du sous-probleme.",
            ),
            (
                "Coupes",
                "Eliminer un noeud si la relaxation est infaisable ou si sa borne depasse le meilleur cout connu.",
            ),
            (
                "Solution entiere",
                "Si toutes les variables binaires sont entieres, mettre a jour l'incumbent.",
            ),
            (
                "Branchement",
                "Choisir une variable fractionnaire et creer deux fils : variable = 0 et variable = 1.",
            ),
            (
                "Exploration",
                "Repeter par niveau pour garder un arbre lisible et suivre les coupes.",
            ),
            (
                "Chemin gagnant",
                "Le meilleur noeud entier donne les arcs utilises dans les tournees.",
            ),
            (
                "Sorties",
                "Arbre Branch and Bound, graphe solution et fichier texte.",
            ),
        ],
    },
}


def wrap(text, width=28):
    return "\n".join(textwrap.wrap(text, width=width))


def draw_step_tree(key, definition, output_file):
    steps = definition["steps"]
    main_color = definition["color"]
    count = len(steps)
    width = max(18, count * 2.75)
    fig, ax = plt.subplots(figsize=(width, 5.1))
    ax.set_xlim(-0.7, count - 0.3)
    ax.set_ylim(-0.35, 0.72)
    ax.axis("off")

    for index, (step_title, detail) in enumerate(steps):
        fill = "#dcfce7" if index == count - 1 else "#f8fafc"
        border = "#166534" if index == count - 1 else main_color
        label = f"{index + 1}. {step_title}\n{wrap(detail)}"
        ax.text(
            index,
            0.35,
            label,
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.52,rounding_size=0.14",
                "facecolor": fill,
                "edgecolor": border,
                "linewidth": 2.1,
            },
        )

        if index < count - 1:
            ax.annotate(
                "",
                xy=(index + 0.68, 0.35),
                xytext=(index + 0.32, 0.35),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": "#475569",
                    "lw": 2.2,
                    "shrinkA": 6,
                    "shrinkB": 6,
                },
            )

    ax.text(
        -0.55,
        -0.22,
        "Lecture : suivre les fleches de gauche a droite pour comprendre comment la methode transforme les donnees en tournees.",
        ha="left",
        va="center",
        fontsize=9,
        color="#334155",
    )
    ax.set_title(
        f"{definition['title']}\n{definition['subtitle']}",
        fontsize=15,
        fontweight="bold",
        pad=8,
    )
    fig.tight_layout()
    fig.savefig(output_file, dpi=220, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def generate_all_step_trees(output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = {}
    for key, definition in EXACT_STEP_TREES.items():
        output_file = output_dir / f"{key}_arbre_etapes.png"
        draw_step_tree(key, definition, output_file)
        generated[key] = output_file
    return generated


def main():
    parser = argparse.ArgumentParser(
        description="Genere les arbres d'etapes pedagogiques pour les methodes exactes."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Dossier de sortie des images.",
    )
    args = parser.parse_args()
    generated = generate_all_step_trees(args.output_dir)
    print("Arbres d'etapes exactes generes :")
    for key, path in generated.items():
        print(f"- {key}: {path}")


if __name__ == "__main__":
    main()
