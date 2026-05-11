import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from pathlib import Path
from random import Random
import math
import textwrap

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

# =========================================================
# Donnees du probleme
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results" / "GA"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULT_FILE = RESULTS_DIR / "GA_result.txt"
SOLUTION_IMAGE_FILE = RESULTS_DIR / "GA_solution.png"
CONVERGENCE_IMAGE_FILE = RESULTS_DIR / "GA_convergence.png"
EVOLUTION_IMAGE_FILE = RESULTS_DIR / "GA_evolution.png"

names = {
    0: "FST",
    1: "INSAT",
    2: "FSB Bizerte",
    3: "ISSATSO",
    4: "Sfax",
    5: "ISET Gafsa",
    6: "Jendouba",
    7: "ISET Nabeul",
    8: "Faculte des Sciences de Gabes",
}

coords = {
    0: (36.8339, 10.1450),
    1: (36.8385, 10.1905),
    2: (37.2720, 9.8730),
    3: (35.8245, 10.6247),
    4: (34.7398, 10.7600),
    5: (34.4280, 8.7810),
    6: (36.5010, 8.7800),
    7: (36.436394, 10.677295),
    8: (33.84603, 10.09748),
}

c = {
    0: {0: 0, 1: 4, 2: 54, 3: 120, 4: 239, 5: 295, 6: 127, 7: 65, 8: 332},
    1: {0: 4, 1: 0, 2: 56, 3: 119, 4: 239, 5: 297, 6: 131, 7: 62, 8: 333},
    2: {0: 54, 1: 56, 2: 0, 3: 174, 4: 293, 5: 331, 6: 130, 7: 117, 8: 381},
    3: {0: 120, 1: 119, 2: 174, 3: 0, 4: 121, 5: 229, 6: 182, 7: 68, 8: 225},
    4: {0: 239, 1: 239, 2: 293, 3: 121, 4: 0, 5: 184, 6: 265, 7: 189, 8: 117},
    5: {0: 295, 1: 297, 2: 331, 3: 229, 4: 184, 5: 0, 6: 231, 7: 282, 8: 137},
    6: {0: 127, 1: 131, 2: 130, 3: 182, 4: 265, 5: 231, 6: 0, 7: 170, 8: 319},
    7: {0: 65, 1: 62, 2: 117, 3: 68, 4: 189, 5: 282, 6: 170, 7: 0, 8: 293},
    8: {0: 332, 1: 333, 2: 381, 3: 225, 4: 117, 5: 137, 6: 319, 7: 293, 8: 0},
}

DEPOT = 0
N = [node for node in names if node != DEPOT]
MIN_HACKATHONS_PAR_ETUDIANT = 1
MAX_HACKATHONS_PAR_ETUDIANT = 3

POPULATION_SIZE = 120
GENERATIONS = 350
TOURNAMENT_SIZE = 4
ELITE_SIZE = 8
CROSSOVER_RATE = 0.90
MUTATION_RATE = 0.28
RANDOM_SEED = 42


# =========================================================
# Fonctions utilitaires
# =========================================================

def route_cost(route):
    return sum(c[route[i]][route[i + 1]] for i in range(len(route) - 1))


def total_cost(routes):
    return sum(route_cost(route) for route in routes)


def pretty_route(route):
    return " -> ".join(names[node] for node in route)


def wrapped_name(node, width=13):
    return "\n".join(textwrap.wrap(names[node], width=width))


def show_or_close_current_figure():
    backend = plt.get_backend().lower()
    if "agg" in backend:
        plt.close()
    else:
        plt.show()


def check_feasibility(num_students):
    if num_students <= 0:
        raise ValueError("Le nombre d'etudiants doit etre strictement positif.")
    if num_students > len(N):
        raise ValueError("Impossible : plus d'etudiants que de hackathons.")
    if len(N) < num_students * MIN_HACKATHONS_PAR_ETUDIANT:
        raise ValueError("Impossible : pas assez de hackathons pour tous les etudiants.")
    if len(N) > num_students * MAX_HACKATHONS_PAR_ETUDIANT:
        raise ValueError(
            "Impossible avec l'equilibrage : "
            f"{num_students} etudiants peuvent visiter au maximum "
            f"{num_students * MAX_HACKATHONS_PAR_ETUDIANT} hackathons."
        )


# =========================================================
# Representation genetique
# =========================================================

def random_split_sizes(num_students, rng):
    """Cree des tailles de tournees entre min et max dont la somme vaut len(N)."""
    sizes = [MIN_HACKATHONS_PAR_ETUDIANT] * num_students
    remaining = len(N) - sum(sizes)

    while remaining > 0:
        candidates = [idx for idx, size in enumerate(sizes) if size < MAX_HACKATHONS_PAR_ETUDIANT]
        idx = rng.choice(candidates)
        sizes[idx] += 1
        remaining -= 1

    rng.shuffle(sizes)
    return sizes


def repair_split_sizes(sizes, num_students, rng):
    sizes = [max(MIN_HACKATHONS_PAR_ETUDIANT, min(MAX_HACKATHONS_PAR_ETUDIANT, size)) for size in sizes]

    while sum(sizes) < len(N):
        candidates = [idx for idx, size in enumerate(sizes) if size < MAX_HACKATHONS_PAR_ETUDIANT]
        sizes[rng.choice(candidates)] += 1

    while sum(sizes) > len(N):
        candidates = [idx for idx, size in enumerate(sizes) if size > MIN_HACKATHONS_PAR_ETUDIANT]
        sizes[rng.choice(candidates)] -= 1

    return sizes


def create_individual(num_students, rng):
    permutation = N[:]
    rng.shuffle(permutation)
    sizes = random_split_sizes(num_students, rng)
    return {"permutation": permutation, "sizes": sizes}


def decode_individual(individual):
    routes = []
    index = 0

    for size in individual["sizes"]:
        chunk = individual["permutation"][index:index + size]
        routes.append([DEPOT] + chunk + [DEPOT])
        index += size

    return routes


def fitness(individual):
    return total_cost(decode_individual(individual))


# =========================================================
# Operateurs genetiques
# =========================================================

def tournament_selection(population, costs, rng):
    candidates = rng.sample(range(len(population)), TOURNAMENT_SIZE)
    best_index = min(candidates, key=lambda idx: costs[idx])
    return population[best_index]


def order_crossover(parent_a, parent_b, rng):
    perm_a = parent_a["permutation"]
    perm_b = parent_b["permutation"]
    n = len(perm_a)

    start, end = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[start:end + 1] = perm_a[start:end + 1]

    fill_values = [city for city in perm_b if city not in child]
    fill_index = 0

    for idx in range(n):
        if child[idx] is None:
            child[idx] = fill_values[fill_index]
            fill_index += 1

    return child


def crossover(parent_a, parent_b, num_students, rng):
    if rng.random() > CROSSOVER_RATE:
        return {
            "permutation": parent_a["permutation"][:],
            "sizes": parent_a["sizes"][:],
        }

    child_permutation = order_crossover(parent_a, parent_b, rng)
    child_sizes = []

    for size_a, size_b in zip(parent_a["sizes"], parent_b["sizes"]):
        child_sizes.append(rng.choice([size_a, size_b]))

    child_sizes = repair_split_sizes(child_sizes, num_students, rng)
    return {"permutation": child_permutation, "sizes": child_sizes}


def mutate(individual, num_students, rng):
    child = {
        "permutation": individual["permutation"][:],
        "sizes": individual["sizes"][:],
    }

    if rng.random() < MUTATION_RATE:
        i, j = rng.sample(range(len(child["permutation"])), 2)
        child["permutation"][i], child["permutation"][j] = child["permutation"][j], child["permutation"][i]

    if rng.random() < MUTATION_RATE:
        i, j = sorted(rng.sample(range(len(child["permutation"])), 2))
        child["permutation"][i:j + 1] = reversed(child["permutation"][i:j + 1])

    if rng.random() < MUTATION_RATE and num_students > 1:
        donors = [idx for idx, size in enumerate(child["sizes"]) if size > MIN_HACKATHONS_PAR_ETUDIANT]
        receivers = [idx for idx, size in enumerate(child["sizes"]) if size < MAX_HACKATHONS_PAR_ETUDIANT]
        if donors and receivers:
            donor = rng.choice(donors)
            receiver = rng.choice(receivers)
            if donor != receiver:
                child["sizes"][donor] -= 1
                child["sizes"][receiver] += 1

    child["sizes"] = repair_split_sizes(child["sizes"], num_students, rng)
    return child


def improve_routes_locally(individual):
    """Petite amelioration 2-opt sur chaque route de l'individu final."""
    routes = decode_individual(individual)
    improved_routes = []

    for route in routes:
        best_route = route[:]
        best_cost = route_cost(best_route)
        changed = True

        while changed:
            changed = False
            for i in range(1, len(best_route) - 2):
                for j in range(i + 1, len(best_route) - 1):
                    candidate = best_route[:]
                    candidate[i:j + 1] = reversed(candidate[i:j + 1])
                    candidate_cost = route_cost(candidate)
                    if candidate_cost < best_cost:
                        best_route = candidate
                        best_cost = candidate_cost
                        changed = True

        improved_routes.append(best_route)

    permutation = []
    sizes = []
    for route in improved_routes:
        cities = route[1:-1]
        permutation.extend(cities)
        sizes.append(len(cities))

    return {"permutation": permutation, "sizes": sizes}


# =========================================================
# Algorithme genetique
# =========================================================

def solve_mtsp_genetic(num_students):
    check_feasibility(num_students)
    rng = Random(RANDOM_SEED)

    population = [create_individual(num_students, rng) for _ in range(POPULATION_SIZE)]
    best_individual = None
    best_cost = math.inf
    history = []
    snapshots = []

    for generation in range(GENERATIONS + 1):
        costs = [fitness(individual) for individual in population]
        ranked = sorted(range(len(population)), key=lambda idx: costs[idx])

        generation_best = population[ranked[0]]
        generation_best_cost = costs[ranked[0]]
        average_cost = sum(costs) / len(costs)

        if generation_best_cost < best_cost:
            best_cost = generation_best_cost
            best_individual = {
                "permutation": generation_best["permutation"][:],
                "sizes": generation_best["sizes"][:],
            }

        history.append({
            "generation": generation,
            "best": best_cost,
            "generation_best": generation_best_cost,
            "average": average_cost,
        })

        if generation % 50 == 0 or generation == GENERATIONS:
            snapshots.append({
                "generation": generation,
                "best": best_cost,
                "generation_best": generation_best_cost,
                "average": average_cost,
                "routes": decode_individual(best_individual),
            })

        if generation == GENERATIONS:
            break

        new_population = [
            {
                "permutation": population[idx]["permutation"][:],
                "sizes": population[idx]["sizes"][:],
            }
            for idx in ranked[:ELITE_SIZE]
        ]

        while len(new_population) < POPULATION_SIZE:
            parent_a = tournament_selection(population, costs, rng)
            parent_b = tournament_selection(population, costs, rng)
            child = crossover(parent_a, parent_b, num_students, rng)
            child = mutate(child, num_students, rng)
            new_population.append(child)

        population = new_population

    best_individual = improve_routes_locally(best_individual)
    best_routes = decode_individual(best_individual)
    best_cost = total_cost(best_routes)
    history[-1]["best"] = best_cost
    snapshots[-1]["best"] = best_cost
    snapshots[-1]["routes"] = best_routes

    return best_cost, best_routes, history, snapshots


# =========================================================
# Sorties et visualisations
# =========================================================

def draw_solution(routes, output_file):
    graph = nx.DiGraph()
    for node in names:
        graph.add_node(node)

    for route in routes:
        for index in range(len(route) - 1):
            graph.add_edge(route[index], route[index + 1], weight=c[route[index]][route[index + 1]])

    pos = {
        0: (0.0, 2.7),
        1: (1.0, 3.05),
        2: (-1.4, 4.05),
        3: (2.7, 1.35),
        4: (2.9, -0.55),
        5: (-2.55, -1.4),
        6: (-3.2, 2.15),
        7: (3.7, 2.55),
        8: (0.7, -2.35),
    }
    base_colors = [
        "#2563eb",
        "#dc2626",
        "#f59e0b",
        "#7c3aed",
        "#0891b2",
        "#4d7c0f",
        "#be185d",
        "#92400e",
    ]
    student_colors = base_colors[:len(routes)]

    owner = {}
    for student, route in enumerate(routes):
        for node in route:
            if node != DEPOT:
                owner[node] = student

    node_colors = []
    for node in graph.nodes():
        if node == DEPOT:
            node_colors.append("#16a34a")
        else:
            node_colors.append(student_colors[owner[node]])

    plt.figure(figsize=(20, 13))
    nx.draw_networkx_nodes(
        graph,
        pos,
        node_color=node_colors,
        node_size=9400,
        edgecolors="#111827",
        linewidths=2.2,
        alpha=0.96,
    )

    label_pos = pos
    labels = {node: wrapped_name(node) for node in names}
    nx.draw_networkx_labels(
        graph,
        label_pos,
        labels=labels,
        font_size=10,
        font_weight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#111827", "alpha": 0.92},
    )

    for student, route in enumerate(routes):
        edges = [(route[index], route[index + 1]) for index in range(len(route) - 1)]
        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=edges,
            edge_color=student_colors[student],
            width=5.2,
            arrows=True,
            arrowsize=32,
            connectionstyle=f"arc3,rad={0.08 + 0.04 * student}",
        )

    edge_labels = {}
    for route in routes:
        for index in range(len(route) - 1):
            i, j = route[index], route[index + 1]
            edge_labels[(i, j)] = c[i][j]

    nx.draw_networkx_edge_labels(
        graph,
        pos,
        edge_labels=edge_labels,
        font_size=11,
        rotate=False,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.92},
    )

    legend = [
        Line2D([0], [0], color="#16a34a", lw=0, marker="o", markerfacecolor="#16a34a",
               markeredgecolor="#111827", markersize=14, label="Depot : FST")
    ]
    for student in range(len(routes)):
        legend.append(Line2D([0], [0], color=student_colors[student], lw=3, label=f"Etudiant {student + 1}"))

    plt.legend(handles=legend, loc="upper right", fontsize=12)
    plt.title("Solution mTSP par algorithme genetique", fontsize=14, fontweight="bold")
    plt.axis("off")
    plt.margins(0.12)
    plt.tight_layout()
    plt.savefig(output_file, dpi=220)
    show_or_close_current_figure()


def draw_convergence(history, output_file):
    generations = [item["generation"] for item in history]
    best_values = [item["best"] for item in history]
    generation_best_values = [item["generation_best"] for item in history]
    average_values = [item["average"] for item in history]

    plt.figure(figsize=(12, 6))
    plt.plot(generations, best_values, color="#16a34a", linewidth=2.8, label="Meilleur global")
    plt.plot(generations, generation_best_values, color="#2563eb", linewidth=1.7, alpha=0.85, label="Meilleur generation")
    plt.plot(generations, average_values, color="#f59e0b", linewidth=1.5, alpha=0.75, label="Moyenne population")
    plt.xlabel("Generation")
    plt.ylabel("Distance totale")
    plt.title("Convergence de l'algorithme genetique", fontsize=13, fontweight="bold")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=220)
    show_or_close_current_figure()


def draw_evolution_tree(snapshots, output_file):
    fig, ax = plt.subplots(figsize=(18, 7))
    ax.set_xlim(-0.5, len(snapshots) - 0.5)
    ax.set_ylim(-0.4, 1.1)
    ax.axis("off")

    def draw_box(x_pos, y_pos, label, fill, border):
        ax.text(
            x_pos,
            y_pos,
            label,
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.45,rounding_size=0.14",
                "facecolor": fill,
                "edgecolor": border,
                "linewidth": 2.0,
            },
        )

    for index, snapshot in enumerate(snapshots):
        routes_summary = "\n".join(
            f"E{student + 1}: {route_cost(route)}"
            for student, route in enumerate(snapshot["routes"])
        )
        label = (
            f"Generation {snapshot['generation']}\n"
            f"Best = {snapshot['best']:.0f}\n"
            f"Moyenne = {snapshot['average']:.1f}\n"
            f"{routes_summary}"
        )
        fill = "#dcfce7" if index == len(snapshots) - 1 else "#eff6ff"
        border = "#15803d" if index == len(snapshots) - 1 else "#2563eb"
        draw_box(index, 0.55, label, fill, border)

        if index > 0:
            ax.annotate(
                "",
                xy=(index - 0.28, 0.55),
                xytext=(index - 1 + 0.28, 0.55),
                arrowprops={"arrowstyle": "-|>", "color": "#475569", "lw": 2.2},
            )

    ax.set_title("Evolution de l'algorithme genetique par generations", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_file, dpi=220, bbox_inches="tight", pad_inches=0.25)
    show_or_close_current_figure()


def write_result_file(num_students, best_cost, routes, history):
    lines = [
        "=========================================================",
        "RESULTAT METAHEURISTIQUE - ALGORITHME GENETIQUE",
        "=========================================================",
        f"Nombre d'etudiants : {num_students}",
        f"Equilibrage        : {MIN_HACKATHONS_PAR_ETUDIANT} a {MAX_HACKATHONS_PAR_ETUDIANT} hackathons par etudiant",
        f"Taille population  : {POPULATION_SIZE}",
        f"Generations        : {GENERATIONS}",
        f"Taux crossover     : {CROSSOVER_RATE}",
        f"Taux mutation      : {MUTATION_RATE}",
        f"Seed               : {RANDOM_SEED}",
        f"Meilleur cout      : {best_cost}",
        "",
        "=========================================================",
        "TOURNEES TROUVEES",
        "=========================================================",
    ]

    for student, route in enumerate(routes, start=1):
        lines.append(f"Etudiant {student} : {pretty_route(route)}")
        lines.append(f"Hackathons  : {len(route) - 2}")
        lines.append(f"Cout        : {route_cost(route)}")
        lines.append("")

    lines.extend([
        "=========================================================",
        "EVOLUTION",
        "=========================================================",
    ])

    for item in history[::50]:
        lines.append(
            f"Generation {item['generation']:>3} | "
            f"meilleur global = {item['best']:.0f} | "
            f"meilleur generation = {item['generation_best']:.0f} | "
            f"moyenne = {item['average']:.2f}"
        )

    lines.extend([
        "",
        "=========================================================",
        "FICHIERS GENERES",
        "=========================================================",
        f"Graphe solution : {SOLUTION_IMAGE_FILE}",
        f"Convergence     : {CONVERGENCE_IMAGE_FILE}",
        f"Evolution GA    : {EVOLUTION_IMAGE_FILE}",
    ])

    RESULT_FILE.write_text("\n".join(lines), encoding="utf-8")


# =========================================================
# Programme principal
# =========================================================

if __name__ == "__main__":
    m = int(input("Donnez le nombre d'etudiants : "))

    try:
        best_cost, routes, history, snapshots = solve_mtsp_genetic(m)

        print("\n========== RESULTAT ALGORITHME GENETIQUE ==========")
        print(f"Nombre d'etudiants : {m}")
        print(f"Meilleur cout      : {best_cost}\n")

        for student, route in enumerate(routes, start=1):
            print(f"Etudiant {student} : {pretty_route(route)}")
            print(f"Hackathons  : {len(route) - 2}")
            print(f"Cout        : {route_cost(route)}\n")

        draw_solution(routes, SOLUTION_IMAGE_FILE)
        draw_convergence(history, CONVERGENCE_IMAGE_FILE)
        draw_evolution_tree(snapshots, EVOLUTION_IMAGE_FILE)
        write_result_file(m, best_cost, routes, history)

        print("========== FICHIERS ==========")
        print(f"Resultat texte : {RESULT_FILE}")
        print(f"Solution       : {SOLUTION_IMAGE_FILE}")
        print(f"Convergence    : {CONVERGENCE_IMAGE_FILE}")
        print(f"Evolution GA   : {EVOLUTION_IMAGE_FILE}")

    except ValueError as error:
        print("\nErreur :", error)
