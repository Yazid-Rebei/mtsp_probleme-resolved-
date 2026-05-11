import argparse
import os
import textwrap
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "results" / "arbres_etapes"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


META_STEP_TREES = {
    "GA": {
        "title": "Arbre d'etapes - Algorithme genetique",
        "subtitle": "Population, selection, croisement, mutation et amelioration locale",
        "color": "#2563eb",
        "steps": [
            (
                "Codage",
                "Un individu contient une permutation des hackathons et les tailles des tournees.",
            ),
            (
                "Population",
                "Creer plusieurs solutions aleatoires faisables pour explorer l'espace.",
            ),
            (
                "Fitness",
                "Evaluer chaque individu avec la distance totale des tournees decodees.",
            ),
            (
                "Selection",
                "Garder les meilleurs par elitisme et choisir des parents par tournoi.",
            ),
            (
                "Croisement",
                "Melanger deux parents avec un order crossover sur la permutation.",
            ),
            (
                "Mutation",
                "Echanger, inverser ou deplacer des hackathons puis reparer les tailles.",
            ),
            (
                "Generations",
                "Repeter evaluation et reproduction jusqu'a la derniere generation.",
            ),
            (
                "Sorties",
                "Appliquer 2-opt local, sauvegarder courbe de convergence et graphe solution.",
            ),
        ],
    },
    "SA": {
        "title": "Arbre d'etapes - Recuit simule",
        "subtitle": "Exploration controlee par temperature",
        "color": "#dc2626",
        "steps": [
            (
                "Solution initiale",
                "Construire une solution faisable aleatoire.",
            ),
            (
                "Temperature",
                "Demarrer haut pour accepter parfois de mauvais mouvements.",
            ),
            (
                "Voisin",
                "Muter la solution courante par swap, inversion ou transfert de taille.",
            ),
            (
                "Delta",
                "Comparer le cout voisin au cout courant.",
            ),
            (
                "Acceptation",
                "Accepter toujours une amelioration, sinon accepter avec exp(-delta/T).",
            ),
            (
                "Refroidissement",
                "Reduire T avec alpha et continuer tant que T reste au-dessus du seuil.",
            ),
            (
                "Meilleur global",
                "Memoriser la meilleure solution rencontree pendant toute la recherche.",
            ),
            (
                "Sorties",
                "Appliquer 2-opt local, sauvegarder evolution temperature et solution.",
            ),
        ],
    },
    "Tabou": {
        "title": "Arbre d'etapes - Recherche tabou",
        "subtitle": "Voisinage, memoire courte et aspiration",
        "color": "#7c3aed",
        "steps": [
            (
                "Solution initiale",
                "Creer une tournee faisable par etudiant.",
            ),
            (
                "Voisinage",
                "Generer plusieurs voisins par swap, inversion ou transfert de hackathon.",
            ),
            (
                "Liste tabou",
                "Interdire temporairement les mouvements recents pour eviter les cycles.",
            ),
            (
                "Aspiration",
                "Autoriser un mouvement tabou s'il bat le meilleur cout global.",
            ),
            (
                "Choix",
                "Prendre le meilleur voisin admissible comme nouvelle solution courante.",
            ),
            (
                "Memoire",
                "Ajouter le mouvement et la signature de solution dans la liste tabou.",
            ),
            (
                "Iterations",
                "Repeter jusqu'a la limite et suivre courant versus meilleur global.",
            ),
            (
                "Sorties",
                "Appliquer 2-opt local, sauvegarder convergence, evolution et solution.",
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
        "Lecture : suivre les fleches de gauche a droite pour voir comment la recherche approche une bonne solution.",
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
    for key, definition in META_STEP_TREES.items():
        output_file = output_dir / f"{key}_arbre_etapes.png"
        draw_step_tree(key, definition, output_file)
        generated[key] = output_file
    return generated


def main():
    parser = argparse.ArgumentParser(
        description="Genere les arbres d'etapes pedagogiques pour les metaheuristiques."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Dossier de sortie des images.",
    )
    args = parser.parse_args()
    generated = generate_all_step_trees(args.output_dir)
    print("Arbres d'etapes metaheuristiques generes :")
    for key, path in generated.items():
        print(f"- {key}: {path}")


if __name__ == "__main__":
    main()
