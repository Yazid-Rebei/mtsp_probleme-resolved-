from itertools import combinations, permutations
from pathlib import Path
import math
import os
import textwrap

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

# =========================================================
# Donnees du probleme
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results" / "DP"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULT_FILE = RESULTS_DIR / "DP_result.txt"
STEP_LOG_FILE = RESULTS_DIR / "DP_etapes_calcul.txt"
STATE_GRAPH_FILE = RESULTS_DIR / "DP_arbre_calcul.png"
SOLUTION_IMAGE_FILE = RESULTS_DIR / "DP_solution.png"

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
V = list(names.keys())
N = [node for node in V if node != DEPOT]
CITY_TO_BIT = {city: index for index, city in enumerate(N)}
BIT_TO_CITY = {index: city for city, index in CITY_TO_BIT.items()}
FULL_MASK = (1 << len(N)) - 1

MIN_HACKATHONS_PAR_ETUDIANT = 1
MAX_HACKATHONS_PAR_ETUDIANT = 3
MAX_STATE_NODES_TO_DRAW = 140


# =========================================================
# Fonctions utilitaires
# =========================================================

def route_cost(route):
    return sum(c[route[i]][route[i + 1]] for i in range(len(route) - 1))


def pretty_route(route):
    return " -> ".join(names[node] for node in route)


def mask_to_cities(mask):
    return [BIT_TO_CITY[index] for index in range(len(N)) if mask & (1 << index)]


def mask_to_names(mask):
    cities = mask_to_cities(mask)
    if not cities:
        return "vide"
    return ", ".join(names[city] for city in cities)


def mask_short(mask):
    cities = mask_to_cities(mask)
    if not cities:
        return "{}"
    return "{" + ",".join(str(city) for city in cities) + "}"


def subset_to_mask(subset):
    mask = 0
    for city in subset:
        mask |= 1 << CITY_TO_BIT[city]
    return mask


def bit_count(mask):
    return mask.bit_count()


def show_or_close_current_figure():
    backend = plt.get_backend().lower()
    if "agg" in backend:
        plt.close()
    else:
        plt.show()


def wrapped_name(node, width=13):
    return "\n".join(textwrap.wrap(names[node], width=width))


# =========================================================
# Etape 1 : cout optimal d'une tournee pour chaque sous-ensemble
# =========================================================

def best_route_for_subset(subset):
    """Calcule la meilleure route FST -> subset -> FST."""
    best_cost = math.inf
    best_route = None

    for order in permutations(subset):
        route = [DEPOT] + list(order) + [DEPOT]
        cost = route_cost(route)
        if cost < best_cost:
            best_cost = cost
            best_route = route

    return best_cost, best_route


def precompute_subset_routes():
    subset_cost = {}
    subset_route = {}
    subset_steps = []

    for size in range(MIN_HACKATHONS_PAR_ETUDIANT, MAX_HACKATHONS_PAR_ETUDIANT + 1):
        for subset in combinations(N, size):
            mask = subset_to_mask(subset)
            cost, route = best_route_for_subset(subset)
            subset_cost[mask] = cost
            subset_route[mask] = route
            subset_steps.append({
                "mask": mask,
                "size": size,
                "cost": cost,
                "route": route,
            })

    return subset_cost, subset_route, subset_steps


# =========================================================
# Etape 2 : programmation dynamique d'affectation
# =========================================================

def solve_mtsp_dynamic(num_students):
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

    subset_cost, subset_route, subset_steps = precompute_subset_routes()

    dp = [{0: 0}]
    parent = {}
    state_steps = [{
        "id": 0,
        "kind": "state",
        "student": 0,
        "mask": 0,
        "cost": 0,
        "from": None,
        "chosen_subset": 0,
        "improved": True,
    }]

    step_id = 1

    for k in range(1, num_students + 1):
        dp.append({})

        for previous_mask, previous_cost in dp[k - 1].items():
            remaining_mask = FULL_MASK ^ previous_mask

            for subset_mask, route_cost_value in subset_cost.items():
                if subset_mask & previous_mask:
                    continue

                new_mask = previous_mask | subset_mask
                remaining_after = bit_count(FULL_MASK ^ new_mask)
                students_left = num_students - k

                if remaining_after < students_left * MIN_HACKATHONS_PAR_ETUDIANT:
                    continue
                if remaining_after > students_left * MAX_HACKATHONS_PAR_ETUDIANT:
                    continue

                candidate_cost = previous_cost + route_cost_value
                old_cost = dp[k].get(new_mask, math.inf)
                improved = candidate_cost < old_cost

                state_steps.append({
                    "id": step_id,
                    "kind": "state",
                    "student": k,
                    "mask": new_mask,
                    "cost": candidate_cost,
                    "from": (k - 1, previous_mask),
                    "chosen_subset": subset_mask,
                    "improved": improved,
                    "old_cost": old_cost,
                })
                step_id += 1

                if improved:
                    dp[k][new_mask] = candidate_cost
                    parent[(k, new_mask)] = (previous_mask, subset_mask)

    if FULL_MASK not in dp[num_students]:
        return math.inf, None, subset_steps, state_steps, dp, parent, subset_route

    routes = []
    current_mask = FULL_MASK

    for k in range(num_students, 0, -1):
        previous_mask, subset_mask = parent[(k, current_mask)]
        routes.append(subset_route[subset_mask])
        current_mask = previous_mask

    routes.reverse()
    return dp[num_students][FULL_MASK], routes, subset_steps, state_steps, dp, parent, subset_route


# =========================================================
# Visualisation arbre/graphe de calcul DP
# =========================================================

def best_path_states(num_students, parent):
    path = set()
    current_mask = FULL_MASK

    for k in range(num_students, 0, -1):
        path.add((k, current_mask))
        previous_mask, _ = parent[(k, current_mask)]
        current_mask = previous_mask

    path.add((0, 0))
    return path


def optimal_state_sequence(num_students, parent):
    if not parent or (num_students, FULL_MASK) not in parent:
        return []

    sequence = []
    current_mask = FULL_MASK

    for k in range(num_students, 0, -1):
        previous_mask, subset_mask = parent[(k, current_mask)]
        sequence.append({
            "student": k,
            "previous_mask": previous_mask,
            "mask": current_mask,
            "subset": subset_mask,
        })
        current_mask = previous_mask

    sequence.reverse()
    return sequence


def draw_dp_state_graph(num_students, state_steps, parent, subset_route, output_file):
    """Dessine un arbre DP lisible : chemin optimal + resume des transitions."""
    sequence = optimal_state_sequence(num_students, parent)
    steps_by_student = {}
    for step in state_steps:
        steps_by_student.setdefault(step["student"], []).append(step)

    figure_width = max(18, 4.8 * (num_students + 2))
    fig, ax = plt.subplots(figsize=(figure_width, 8.5))
    ax.set_xlim(-0.65, num_students + 1.65)
    ax.set_ylim(-1.0, 1.0)
    ax.axis("off")

    optimal_y = 0.45
    summary_y = -0.48

    def draw_box(x_pos, y_pos, text, fill, border, linewidth=2.0, fontsize=9):
        ax.text(
            x_pos,
            y_pos,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.55,rounding_size=0.16",
                "facecolor": fill,
                "edgecolor": border,
                "linewidth": linewidth,
            },
        )

    def draw_arrow(x_start, y_start, x_end, y_end, label="", color="#334155", width=2.0):
        ax.annotate(
            "",
            xy=(x_end - 0.34, y_end),
            xytext=(x_start + 0.34, y_start),
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": width,
                "shrinkA": 4,
                "shrinkB": 4,
            },
        )
        if label:
            ax.text(
                (x_start + x_end) / 2,
                y_start + 0.08,
                label,
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color=color,
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
            )

    def draw_vertical_arrow(x_pos, y_start, y_end):
        ax.annotate(
            "",
            xy=(x_pos, y_end - 0.15),
            xytext=(x_pos, y_start + 0.15),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#64748b",
                "lw": 1.8,
                "shrinkA": 4,
                "shrinkB": 4,
            },
        )

    draw_box(
        0,
        optimal_y,
        "Initialisation\nDP(0, {}) = 0\nAucun hackathon affecte",
        "#ecfdf5",
        "#15803d",
        linewidth=2.8,
        fontsize=10,
    )

    current_cost = 0
    previous_x = 0

    for index, item in enumerate(sequence, start=1):
        k = item["student"]
        mask = item["mask"]
        subset = item["subset"]
        route = subset_route[subset]
        subset_cost = route_cost(route)
        current_cost += subset_cost

        route_text = textwrap.fill(pretty_route(route), width=30)
        label = (
            f"Etape {k}\n"
            f"DP({k}, {mask_short(mask)}) = {current_cost}\n"
            f"Ajout E{k}: {mask_short(subset)}\n"
            f"Cout tournee: {subset_cost}\n"
            f"{route_text}"
        )
        draw_box(k, optimal_y, label, "#dcfce7", "#15803d", linewidth=2.8, fontsize=9)
        draw_arrow(previous_x, optimal_y, k, optimal_y, label=f"+ {mask_short(subset)}", color="#15803d", width=3.0)

        candidate_steps = [
            step for step in steps_by_student.get(k, [])
            if step.get("from") and step["from"][0] == k - 1
        ]
        improved_count = sum(1 for step in candidate_steps if step["improved"])
        best_candidate = min(candidate_steps, key=lambda step: step["cost"], default=None)

        if best_candidate is None:
            summary = f"Transitions etape {k}\nAucun candidat"
        else:
            summary = (
                f"Transitions etape {k}\n"
                f"Candidats testes : {len(candidate_steps)}\n"
                f"Etats ameliores  : {improved_count}\n"
                f"Min local : DP({k}, {mask_short(best_candidate['mask'])})\n"
                f"Cout min local : {best_candidate['cost']:.0f}"
            )
        draw_box(k, summary_y, summary, "#eff6ff", "#2563eb", linewidth=1.8, fontsize=8)
        draw_vertical_arrow(k, summary_y, optimal_y)
        ax.text(
            k + 0.08,
            (summary_y + optimal_y) / 2,
            "min",
            ha="left",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="#475569",
        )
        previous_x = k

    draw_box(
        num_students + 1,
        optimal_y,
        f"Solution finale\nDP({num_students}, Tous) = {current_cost}\nToutes les villes sont affectees",
        "#bbf7d0",
        "#166534",
        linewidth=3.0,
        fontsize=10,
    )
    draw_arrow(previous_x, optimal_y, num_students + 1, optimal_y, label="fin", color="#15803d", width=3.0)

    legend_items = [
        ("#ecfdf5", "#15803d", "Etat DP conserve dans le chemin optimal"),
        ("#eff6ff", "#2563eb", "Resume des transitions testees a cette etape"),
        ("#bbf7d0", "#166534", "Solution finale"),
    ]
    for idx, (fill, border, text) in enumerate(legend_items):
        x_pos = -0.45 + idx * 1.55
        y_pos = -0.9
        ax.text(
            x_pos,
            y_pos,
            text,
            ha="left",
            va="center",
            fontsize=8,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": fill,
                "edgecolor": border,
                "linewidth": 1.4,
            },
        )

    title = "Arbre de calcul Programmation Dynamique : chemin optimal et transitions calculees"
    ax.set_title(title, fontsize=15, fontweight="bold", pad=16)
    fig.tight_layout()
    fig.savefig(output_file, dpi=220, bbox_inches="tight", pad_inches=0.25)
    show_or_close_current_figure()


def draw_solution(routes, output_file):
    graph = nx.DiGraph()
    for node in V:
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
        "#2563eb",  # bleu
        "#dc2626",  # rouge
        "#f59e0b",  # orange
        "#7c3aed",  # violet
        "#0891b2",  # cyan
        "#4d7c0f",  # vert olive
        "#be185d",  # rose
        "#92400e",  # brun
    ]
    student_colors = base_colors[:len(routes)]

    node_owner = {}
    for k, route in enumerate(routes):
        for node in route:
            if node != DEPOT:
                node_owner[node] = k

    node_colors = []
    for node in graph.nodes():
        if node == DEPOT:
            node_colors.append("#16a34a")
        else:
            node_colors.append(student_colors[node_owner[node]])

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
    labels = {node: wrapped_name(node) for node in V}
    nx.draw_networkx_labels(
        graph,
        label_pos,
        labels=labels,
        font_size=10,
        font_weight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#111827", "alpha": 0.92},
    )

    for k, route in enumerate(routes):
        route_edges = [(route[index], route[index + 1]) for index in range(len(route) - 1)]
        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=route_edges,
            edge_color=student_colors[k],
            width=5.2,
            arrows=True,
            arrowsize=32,
            connectionstyle=f"arc3,rad={0.08 + 0.04 * k}",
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
    for k in range(len(routes)):
        legend.append(Line2D([0], [0], color=student_colors[k], lw=3, label=f"Etudiant {k + 1}"))

    plt.legend(handles=legend, loc="upper right", fontsize=12)
    plt.title("Solution trouvee par programmation dynamique", fontsize=14, fontweight="bold")
    plt.axis("off")
    plt.margins(0.12)
    plt.tight_layout()
    plt.savefig(output_file, dpi=220)
    show_or_close_current_figure()


def write_result_file(num_students, cost, routes, subset_steps, state_steps):
    lines = [
        "=========================================================",
        "RESULTAT PROGRAMMATION DYNAMIQUE - mTSP",
        "=========================================================",
        f"Nombre d'etudiants : {num_students}",
        f"Equilibrage        : {MIN_HACKATHONS_PAR_ETUDIANT} a {MAX_HACKATHONS_PAR_ETUDIANT} hackathons par etudiant",
        f"Sous-tournees calculees : {len(subset_steps)}",
        f"Etapes DP enregistrees  : {len(state_steps)}",
        f"Cout total optimal      : {cost}",
        "",
        "=========================================================",
        "TOURNEES TROUVEES",
        "=========================================================",
    ]

    if routes is None:
        lines.append("Aucune solution faisable trouvee.")
    else:
        for k, route in enumerate(routes, start=1):
            lines.append(f"Etudiant {k} : {pretty_route(route)}")
            lines.append(f"Hackathons  : {len(route) - 2}")
            lines.append(f"Cout        : {route_cost(route)}")
            lines.append("")

    lines.extend([
        "=========================================================",
        "FICHIERS GENERES",
        "=========================================================",
        f"Arbre de calcul DP : {STATE_GRAPH_FILE}",
        f"Etapes detaillees  : {STEP_LOG_FILE}",
        f"Graphe solution    : {SOLUTION_IMAGE_FILE}",
    ])

    RESULT_FILE.write_text("\n".join(lines), encoding="utf-8")


def write_step_log(subset_steps, state_steps):
    lines = [
        "=========================================================",
        "DETAIL DES ETAPES DE PROGRAMMATION DYNAMIQUE",
        "=========================================================",
        "",
        "ETAPE 1 : calcul du meilleur circuit pour chaque sous-ensemble",
        "---------------------------------------------------------",
    ]

    for step in subset_steps:
        lines.append(
            f"Subset {mask_short(step['mask'])} | cout = {step['cost']} | "
            f"route = {pretty_route(step['route'])}"
        )

    lines.extend([
        "",
        "ETAPE 2 : transitions DP",
        "---------------------------------------------------------",
        "Formule : DP(k, S union A) = min(DP(k, S union A), DP(k-1, S) + cout(A))",
        "",
    ])

    for step in state_steps:
        if step["from"] is None:
            lines.append("Initialisation : DP(0, {}) = 0")
            continue

        previous_k, previous_mask = step["from"]
        status = "ameliore" if step["improved"] else "ignore"
        old_cost = step.get("old_cost", math.inf)
        old_text = "inf" if old_cost == math.inf else f"{old_cost:.0f}"
        lines.append(
            f"{status.upper()} | "
            f"DP({previous_k}, {mask_short(previous_mask)}) + {mask_short(step['chosen_subset'])} "
            f"-> DP({step['student']}, {mask_short(step['mask'])}) | "
            f"ancien = {old_text} | nouveau = {step['cost']:.0f}"
        )

    STEP_LOG_FILE.write_text("\n".join(lines), encoding="utf-8")


# =========================================================
# Programme principal
# =========================================================

if __name__ == "__main__":
    m = int(input("Donnez le nombre d'etudiants : "))

    try:
        cost, routes, subset_steps, state_steps, dp, parent, subset_route = solve_mtsp_dynamic(m)

        print("\n========== RESULTAT PROGRAMMATION DYNAMIQUE ==========")
        print(f"Nombre d'etudiants     : {m}")
        print(f"Sous-tournees calculees: {len(subset_steps)}")
        print(f"Etapes DP enregistrees : {len(state_steps)}")

        if routes is None:
            print("Aucune solution faisable trouvee.")
        else:
            print(f"Cout total optimal     : {cost}\n")
            for index, route in enumerate(routes, start=1):
                print(f"Etudiant {index} : {pretty_route(route)}")
                print(f"Hackathons  : {len(route) - 2}")
                print(f"Cout        : {route_cost(route)}\n")

            draw_solution(routes, SOLUTION_IMAGE_FILE)

        draw_dp_state_graph(m, state_steps, parent, subset_route, STATE_GRAPH_FILE)
        write_step_log(subset_steps, state_steps)
        write_result_file(m, cost, routes, subset_steps, state_steps)

        print("========== FICHIERS ==========")
        print(f"Resultat texte    : {RESULT_FILE}")
        print(f"Arbre de calcul DP: {STATE_GRAPH_FILE}")
        print(f"Etapes detaillees : {STEP_LOG_FILE}")
        print(f"Graphe solution   : {SOLUTION_IMAGE_FILE}")

    except ValueError as error:
        print("\nErreur :", error)
