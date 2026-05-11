import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from collections import deque
from pathlib import Path
from random import Random

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx

from Algo_genetic import (
    PROJECT_DIR,
    names,
    c,
    DEPOT,
    N,
    MIN_HACKATHONS_PAR_ETUDIANT,
    MAX_HACKATHONS_PAR_ETUDIANT,
    check_feasibility,
    create_individual,
    decode_individual,
    fitness,
    improve_routes_locally,
    pretty_route,
    route_cost,
    wrapped_name,
    show_or_close_current_figure,
)

# =========================================================
# Parametres
# =========================================================

RESULTS_DIR = PROJECT_DIR / "results" / "Tabou"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULT_FILE = RESULTS_DIR / "Tabou_result.txt"
SOLUTION_IMAGE_FILE = RESULTS_DIR / "Tabou_solution.png"
CONVERGENCE_IMAGE_FILE = RESULTS_DIR / "Tabou_convergence.png"
EVOLUTION_IMAGE_FILE = RESULTS_DIR / "Tabou_evolution.png"

MAX_ITERATIONS = 900
NEIGHBORHOOD_SIZE = 90
TABU_TENURE = 35
RANDOM_SEED = 321

SCHEMA_POS = {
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

COLORS = [
    "#2563eb",
    "#dc2626",
    "#f59e0b",
    "#7c3aed",
    "#0891b2",
    "#4d7c0f",
    "#be185d",
    "#92400e",
]


# =========================================================
# Voisinage
# =========================================================

def solution_signature(individual):
    return tuple(individual["permutation"]), tuple(individual["sizes"])


def repair_sizes(sizes, num_students, rng):
    sizes = [max(MIN_HACKATHONS_PAR_ETUDIANT, min(MAX_HACKATHONS_PAR_ETUDIANT, size)) for size in sizes]
    while sum(sizes) < len(N):
        candidates = [idx for idx, size in enumerate(sizes) if size < MAX_HACKATHONS_PAR_ETUDIANT]
        sizes[rng.choice(candidates)] += 1
    while sum(sizes) > len(N):
        candidates = [idx for idx, size in enumerate(sizes) if size > MIN_HACKATHONS_PAR_ETUDIANT]
        sizes[rng.choice(candidates)] -= 1
    return sizes


def random_neighbor(individual, num_students, rng):
    neighbor = {
        "permutation": individual["permutation"][:],
        "sizes": individual["sizes"][:],
    }

    move_type = rng.choice(["swap", "reverse", "move_size"])

    if move_type == "swap":
        i, j = rng.sample(range(len(neighbor["permutation"])), 2)
        neighbor["permutation"][i], neighbor["permutation"][j] = neighbor["permutation"][j], neighbor["permutation"][i]
        move = ("swap", min(i, j), max(i, j))

    elif move_type == "reverse":
        i, j = sorted(rng.sample(range(len(neighbor["permutation"])), 2))
        neighbor["permutation"][i:j + 1] = reversed(neighbor["permutation"][i:j + 1])
        move = ("reverse", i, j)

    else:
        donors = [idx for idx, size in enumerate(neighbor["sizes"]) if size > MIN_HACKATHONS_PAR_ETUDIANT]
        receivers = [idx for idx, size in enumerate(neighbor["sizes"]) if size < MAX_HACKATHONS_PAR_ETUDIANT]
        if donors and receivers:
            donor = rng.choice(donors)
            receiver = rng.choice(receivers)
            if donor != receiver:
                neighbor["sizes"][donor] -= 1
                neighbor["sizes"][receiver] += 1
            move = ("move_size", donor, receiver)
        else:
            i, j = rng.sample(range(len(neighbor["permutation"])), 2)
            neighbor["permutation"][i], neighbor["permutation"][j] = neighbor["permutation"][j], neighbor["permutation"][i]
            move = ("swap", min(i, j), max(i, j))

    neighbor["sizes"] = repair_sizes(neighbor["sizes"], num_students, rng)
    return neighbor, move


# =========================================================
# Recherche tabou
# =========================================================

def solve_mtsp_tabu(num_students):
    check_feasibility(num_students)
    rng = Random(RANDOM_SEED)

    current = create_individual(num_students, rng)
    current_cost = fitness(current)
    best = {"permutation": current["permutation"][:], "sizes": current["sizes"][:]}
    best_cost = current_cost

    tabu_list = deque(maxlen=TABU_TENURE)
    tabu_set = set()
    history = []
    snapshots = []

    for iteration in range(MAX_ITERATIONS + 1):
        best_candidate = None
        best_candidate_cost = None
        best_move = None

        for _ in range(NEIGHBORHOOD_SIZE):
            candidate, move = random_neighbor(current, num_students, rng)
            candidate_cost = fitness(candidate)
            signature = solution_signature(candidate)

            is_tabu = move in tabu_set or signature in tabu_set
            aspiration = candidate_cost < best_cost

            if is_tabu and not aspiration:
                continue

            if best_candidate is None or candidate_cost < best_candidate_cost:
                best_candidate = candidate
                best_candidate_cost = candidate_cost
                best_move = move

        if best_candidate is None:
            best_candidate, best_move = random_neighbor(current, num_students, rng)
            best_candidate_cost = fitness(best_candidate)

        current = best_candidate
        current_cost = best_candidate_cost

        tabu_list.append(best_move)
        tabu_set.add(best_move)
        tabu_list.append(solution_signature(current))
        tabu_set.add(solution_signature(current))
        while len(tabu_set) > len(tabu_list):
            tabu_set = set(tabu_list)

        if current_cost < best_cost:
            best = {"permutation": current["permutation"][:], "sizes": current["sizes"][:]}
            best_cost = current_cost

        history.append({
            "iteration": iteration,
            "current": current_cost,
            "best": best_cost,
            "move": best_move,
        })

        if iteration % 100 == 0 or iteration == MAX_ITERATIONS:
            snapshots.append({
                "iteration": iteration,
                "best": best_cost,
                "current": current_cost,
                "routes": decode_individual(best),
            })

    best = improve_routes_locally(best)
    routes = decode_individual(best)
    best_cost = sum(route_cost(route) for route in routes)
    history[-1]["best"] = best_cost
    snapshots[-1]["best"] = best_cost
    snapshots[-1]["routes"] = routes

    return best_cost, routes, history, snapshots


# =========================================================
# Visualisation
# =========================================================

def draw_solution(routes, output_file):
    graph = nx.DiGraph()
    for node in names:
        graph.add_node(node)
    for route in routes:
        for idx in range(len(route) - 1):
            graph.add_edge(route[idx], route[idx + 1], weight=c[route[idx]][route[idx + 1]])

    student_colors = COLORS[:len(routes)]
    owner = {}
    for student, route in enumerate(routes):
        for node in route:
            if node != DEPOT:
                owner[node] = student

    node_colors = ["#16a34a" if node == DEPOT else student_colors[owner[node]] for node in graph.nodes()]

    plt.figure(figsize=(20, 13))
    nx.draw_networkx_nodes(
        graph, SCHEMA_POS, node_color=node_colors, node_size=9400,
        edgecolors="#111827", linewidths=2.2, alpha=0.96
    )
    nx.draw_networkx_labels(
        graph, SCHEMA_POS, labels={node: wrapped_name(node) for node in names},
        font_size=10, font_weight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#111827", "alpha": 0.92},
    )

    for student, route in enumerate(routes):
        edges = [(route[idx], route[idx + 1]) for idx in range(len(route) - 1)]
        nx.draw_networkx_edges(
            graph, SCHEMA_POS, edgelist=edges, edge_color=student_colors[student],
            width=5.2, arrows=True, arrowsize=32,
            connectionstyle=f"arc3,rad={0.08 + 0.04 * student}",
        )

    edge_labels = {(route[idx], route[idx + 1]): c[route[idx]][route[idx + 1]]
                   for route in routes for idx in range(len(route) - 1)}
    nx.draw_networkx_edge_labels(
        graph, SCHEMA_POS, edge_labels=edge_labels, font_size=11, rotate=False,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.92},
    )

    legend = [
        Line2D([0], [0], color="#16a34a", lw=0, marker="o", markerfacecolor="#16a34a",
               markeredgecolor="#111827", markersize=14, label="Depot : FST")
    ]
    for student in range(len(routes)):
        legend.append(Line2D([0], [0], color=student_colors[student], lw=3, label=f"Etudiant {student + 1}"))

    plt.legend(handles=legend, loc="upper right", fontsize=12)
    plt.title("Solution mTSP par recherche tabou", fontsize=14, fontweight="bold")
    plt.axis("off")
    plt.margins(0.12)
    plt.tight_layout()
    plt.savefig(output_file, dpi=220)
    show_or_close_current_figure()


def draw_convergence(history, output_file):
    plt.figure(figsize=(12, 6))
    plt.plot([h["iteration"] for h in history], [h["best"] for h in history],
             color="#16a34a", linewidth=2.8, label="Meilleur global")
    plt.plot([h["iteration"] for h in history], [h["current"] for h in history],
             color="#2563eb", alpha=0.65, linewidth=1.2, label="Solution courante")
    plt.xlabel("Iteration")
    plt.ylabel("Distance totale")
    plt.title("Convergence de la recherche tabou", fontsize=13, fontweight="bold")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=220)
    show_or_close_current_figure()


def draw_evolution(snapshots, output_file):
    fig, ax = plt.subplots(figsize=(18, 6))
    ax.set_xlim(-0.5, len(snapshots) - 0.5)
    ax.set_ylim(0, 1)
    ax.axis("off")

    for idx, snap in enumerate(snapshots):
        label = f"Iter {snap['iteration']}\nBest = {snap['best']:.0f}\nCourant = {snap['current']:.0f}"
        fill = "#dcfce7" if idx == len(snapshots) - 1 else "#eff6ff"
        border = "#15803d" if idx == len(snapshots) - 1 else "#2563eb"
        ax.text(idx, 0.5, label, ha="center", va="center", fontsize=9, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.45", "facecolor": fill, "edgecolor": border, "linewidth": 2})
        if idx > 0:
            ax.annotate("", xy=(idx - 0.25, 0.5), xytext=(idx - 1 + 0.25, 0.5),
                        arrowprops={"arrowstyle": "-|>", "color": "#475569", "lw": 2})

    ax.set_title("Evolution de la recherche tabou", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_file, dpi=220, bbox_inches="tight", pad_inches=0.25)
    show_or_close_current_figure()


def write_result_file(num_students, best_cost, routes, history):
    lines = [
        "=========================================================",
        "RESULTAT METAHEURISTIQUE - RECHERCHE TABOU",
        "=========================================================",
        f"Nombre d'etudiants : {num_students}",
        f"Equilibrage        : {MIN_HACKATHONS_PAR_ETUDIANT} a {MAX_HACKATHONS_PAR_ETUDIANT} hackathons par etudiant",
        f"Iterations         : {MAX_ITERATIONS}",
        f"Taille voisinage   : {NEIGHBORHOOD_SIZE}",
        f"Tenure tabou       : {TABU_TENURE}",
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
        "FICHIERS GENERES",
        "=========================================================",
        f"Graphe solution : {SOLUTION_IMAGE_FILE}",
        f"Convergence     : {CONVERGENCE_IMAGE_FILE}",
        f"Evolution tabou : {EVOLUTION_IMAGE_FILE}",
    ])
    RESULT_FILE.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    m = int(input("Donnez le nombre d'etudiants : "))
    try:
        best_cost, routes, history, snapshots = solve_mtsp_tabu(m)
        print("\n========== RESULTAT RECHERCHE TABOU ==========")
        print(f"Nombre d'etudiants : {m}")
        print(f"Meilleur cout      : {best_cost}\n")
        for student, route in enumerate(routes, start=1):
            print(f"Etudiant {student} : {pretty_route(route)}")
            print(f"Hackathons  : {len(route) - 2}")
            print(f"Cout        : {route_cost(route)}\n")

        draw_solution(routes, SOLUTION_IMAGE_FILE)
        draw_convergence(history, CONVERGENCE_IMAGE_FILE)
        draw_evolution(snapshots, EVOLUTION_IMAGE_FILE)
        write_result_file(m, best_cost, routes, history)

        print("========== FICHIERS ==========")
        print(f"Resultat texte : {RESULT_FILE}")
        print(f"Solution       : {SOLUTION_IMAGE_FILE}")
        print(f"Convergence    : {CONVERGENCE_IMAGE_FILE}")
        print(f"Evolution tabou: {EVOLUTION_IMAGE_FILE}")
    except ValueError as error:
        print("\nErreur :", error)
