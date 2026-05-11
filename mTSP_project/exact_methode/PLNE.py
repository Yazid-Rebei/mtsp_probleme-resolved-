from pulp import *
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from pathlib import Path
import re
import textwrap

# =========================================================
# Données du problème
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results" / "PL"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULT_FILE = RESULTS_DIR / "PLNE_result.txt"
SOLVER_LOG_FILE = RESULTS_DIR / "PLNE_solver.log"
SOLUTION_IMAGE_FILE = RESULTS_DIR / "PLNE_solution.png"
TREE_IMAGE_FILE = RESULTS_DIR / "PLNE_arbre_tournees.png"
CALCULATION_TREE_IMAGE_FILE = RESULTS_DIR / "PLNE_arbre_calcul.png"
EVOLUTION_IMAGE_FILE = RESULTS_DIR / "PLNE_evolution.png"

names = {
    0: "FST",
    1: "INSAT",
    2: "FSB Bizerte",
    3: "ISSATSO",
    4: "Sfax",
    5: "ISET Gafsa",
    6: "Jendouba",
    7: "ISET Nabeul",
    8: "Faculté des Sciences de Gabès"
}

coords = {
    0: (36.8339, 10.1450),     # FST - El Manar
    1: (36.8385, 10.1905),     # INSAT - approximation
    2: (37.2720, 9.8730),      # FSB Bizerte - approximation
    3: (35.8245, 10.6247),     # ISSATSO Sousse - approximation
    4: (34.7398, 10.7600),     # Sfax - approximation
    5: (34.4280, 8.7810),      # ISET Gafsa - approximation
    6: (36.5010, 8.7800),      # Jendouba - approximation
    7: (36.436394, 10.677295), # ISET Nabeul
    8: (33.84603, 10.09748)    # Faculté des Sciences de Gabès
}

# Ensemble des sommets
V = list(names.keys())
N = [node for node in V if node != 0]         # hackathons seulement

# Nombre d'étudiants variable
m = int(input("Donnez le nombre d'étudiants : "))
MIN_HACKATHONS_PAR_ETUDIANT = 1
MAX_HACKATHONS_PAR_ETUDIANT = 3

# Vérification de faisabilité
if m <= 0:
    raise ValueError("Le nombre d'étudiants doit être strictement positif.")

if m > len(N):
    raise ValueError(
        "Impossible : il y a plus d'étudiants que de hackathons. "
        "Chaque étudiant doit avoir au moins un hackathon."
    )

if len(N) > m * MAX_HACKATHONS_PAR_ETUDIANT:
    raise ValueError(
        "Impossible avec la contrainte d'equilibrage : "
        f"{m} etudiants peuvent visiter au maximum "
        f"{m * MAX_HACKATHONS_PAR_ETUDIANT} hackathons, mais il y en a {len(N)}."
    )

# Paramètre MTZ
p = len(N)

# Matrice des distances
c = {
    0: {0: 0,   1: 4,   2: 54,  3: 120, 4: 239, 5: 295, 6: 127, 7: 65,  8: 332},
    1: {0: 4,   1: 0,   2: 56,  3: 119, 4: 239, 5: 297, 6: 131, 7: 62,  8: 333},
    2: {0: 54,  1: 56,  2: 0,   3: 174, 4: 293, 5: 331, 6: 130, 7: 117, 8: 381},
    3: {0: 120, 1: 119, 2: 174, 3: 0,   4: 121, 5: 229, 6: 182, 7: 68,  8: 225},
    4: {0: 239, 1: 239, 2: 293, 3: 121, 4: 0,   5: 184, 6: 265, 7: 189, 8: 117},
    5: {0: 295, 1: 297, 2: 331, 3: 229, 4: 184, 5: 0,   6: 231, 7: 282, 8: 137},
    6: {0: 127, 1: 131, 2: 130, 3: 182, 4: 265, 5: 231, 6: 0,   7: 170, 8: 319},
    7: {0: 65,  1: 62,  2: 117, 3: 68,  4: 189, 5: 282, 6: 170, 7: 0,   8: 293},
    8: {0: 332, 1: 333, 2: 381, 3: 225, 4: 117, 5: 137, 6: 319, 7: 293, 8: 0}
}

# =========================================================
# Fonctions utilitaires
# =========================================================

def route_cost(route):
    """Calcule le coût d'une tournée complète."""
    cost = 0
    for i in range(len(route) - 1):
        cost += c[route[i]][route[i + 1]]
    return cost

def close_route_if_needed(route):
    """Ferme une tournée par retour au dépôt si nécessaire."""
    if route[-1] != 0:
        return route + [0]
    return route[:]

def pretty_route(route):
    """Retourne une tournée sous forme lisible."""
    return " -> ".join(names[node] for node in route)

def wrapped_labels(width=13):
    """Prepare des labels plus lisibles pour les graphes."""
    return {
        node: "\n".join(textwrap.wrap(label, width=width))
        for node, label in names.items()
    }

def show_or_close_current_figure():
    """Affiche la figure si possible, sinon ferme proprement en mode console."""
    backend = plt.get_backend().lower()
    if "agg" in backend:
        plt.close()
    else:
        plt.show()

def build_result_text(status, objective_value, selected_arcs, routes):
    """Construit le contenu texte à sauvegarder dans results/PL."""
    lines = [
        "=========================================================",
        "RESULTAT PLNE - mTSP",
        "=========================================================",
        f"Nombre d'etudiants : {m}",
        f"Equilibrage        : {MIN_HACKATHONS_PAR_ETUDIANT} a {MAX_HACKATHONS_PAR_ETUDIANT} hackathons par etudiant",
        f"Statut             : {status}",
        f"Cout total optimal : {objective_value}",
        "",
        "=========================================================",
        "ARCS SELECTIONNES",
        "========================================================="
    ]

    for k, i, j in selected_arcs:
        lines.append(f"Etudiant {k + 1} : {names[i]} -> {names[j]}   (cout = {c[i][j]})")

    lines.extend([
        "",
        "=========================================================",
        "TOURNEES TROUVEES",
        "========================================================="
    ])

    for idx, route in enumerate(routes, start=1):
        lines.append(f"Etudiant {idx} : {pretty_route(route)}")
        lines.append(f"Hackathons    : {len(route) - 2}")
        lines.append(f"Cout          : {route_cost(route)}")
        lines.append("")

    lines.extend([
        "=========================================================",
        "FICHIERS GENERES",
        "=========================================================",
        f"Log solveur       : {SOLVER_LOG_FILE}",
        f"Graphe solution   : {SOLUTION_IMAGE_FILE}",
        f"Arbre des tournees: {TREE_IMAGE_FILE}",
        f"Arbre du calcul   : {CALCULATION_TREE_IMAGE_FILE}",
        f"Evolution solveur : {EVOLUTION_IMAGE_FILE}",
    ])

    return "\n".join(lines)

def parse_cbc_evolution(log_file):
    """Extrait les points d'evolution du solveur CBC depuis son log."""
    if not log_file.exists():
        return []

    points = []
    incumbent = None
    best_bound = None
    initial_bound = None

    continuous_pattern = re.compile(r"Continuous objective value is\s+([-+]?\d+(?:\.\d+)?)")
    integer_pattern = re.compile(r"Integer solution of\s+([-+]?\d+(?:\.\d+)?)\s+found")
    node_pattern = re.compile(
        r"After\s+(\d+)\s+nodes.*?([-+]?\d+(?:\.\d+)?)\s+best solution,\s+best possible\s+([-+]?\d+(?:\.\d+)?)"
    )

    for line in log_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        continuous_match = continuous_pattern.search(line)
        if continuous_match:
            initial_bound = float(continuous_match.group(1))
            best_bound = initial_bound
            points.append((0, incumbent, best_bound))
            continue

        integer_match = integer_pattern.search(line)
        if integer_match:
            incumbent = float(integer_match.group(1))
            points.append((len(points), incumbent, best_bound))
            continue

        node_match = node_pattern.search(line)
        if node_match:
            node_count = int(node_match.group(1))
            incumbent = float(node_match.group(2))
            best_bound = float(node_match.group(3))
            points.append((node_count, incumbent, best_bound))

    return points

def save_evolution_plot(log_file, output_file):
    """Sauvegarde la courbe d'evolution du PLNE pendant la resolution."""
    points = parse_cbc_evolution(log_file)

    plt.figure(figsize=(10, 5))

    has_legend = False

    if points:
        x_values = [p[0] for p in points]
        incumbents = [p[1] for p in points]
        bounds = [p[2] for p in points]

        valid_incumbents = [(x, y) for x, y in zip(x_values, incumbents) if y is not None]
        valid_bounds = [(x, y) for x, y in zip(x_values, bounds) if y is not None]

        if valid_incumbents:
            plt.plot(
                [x for x, _ in valid_incumbents],
                [y for _, y in valid_incumbents],
                marker="o",
                label="Meilleure solution entiere"
            )
            has_legend = True
        if valid_bounds:
            plt.plot(
                [x for x, _ in valid_bounds],
                [y for _, y in valid_bounds],
                marker="s",
                linestyle="--",
                label="Meilleure borne"
            )
            has_legend = True
    else:
        plt.text(
            0.5,
            0.5,
            "CBC a resolu cette instance sans points intermediaires detailles.",
            ha="center",
            va="center",
            transform=plt.gca().transAxes,
            fontsize=11
        )

    plt.title("Evolution du solveur PLNE (CBC)", fontsize=13, fontweight="bold")
    plt.xlabel("Noeuds / etapes du solveur")
    plt.ylabel("Cout")
    plt.grid(True, alpha=0.3)
    if has_legend:
        plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    show_or_close_current_figure()

def draw_routes_tree(routes, output_file):
    """Affiche et sauvegarde un arbre simple des tournees obtenues par PLNE."""
    tree = nx.DiGraph()
    labels = {"root": "Depot\nFST"}
    colors = []

    tree.add_node("root", layer=0)

    for idx, route in enumerate(routes, start=1):
        previous = "root"
        student_node = f"E{idx}"
        tree.add_node(student_node, layer=1)
        tree.add_edge("root", student_node)
        labels[student_node] = f"Etudiant {idx}"

        for step, node in enumerate(route[1:-1], start=1):
            tree_node = f"E{idx}_{step}_{node}"
            tree.add_node(tree_node, layer=step + 1)
            tree.add_edge(previous if previous != "root" else student_node, tree_node)
            labels[tree_node] = "\n".join(textwrap.wrap(names[node], width=12))
            previous = tree_node

        return_node = f"E{idx}_retour"
        tree.add_node(return_node, layer=len(route))
        tree.add_edge(previous if previous != "root" else student_node, return_node)
        labels[return_node] = "Retour\nFST"

    for node in tree.nodes():
        if node == "root":
            colors.append("#2ca02c")
        elif str(node).startswith("E") and "_" not in str(node):
            colors.append("#1f77b4")
        elif "retour" in str(node):
            colors.append("#98df8a")
        else:
            colors.append("#ffbb78")

    try:
        pos = nx.nx_agraph.graphviz_layout(tree, prog="dot")
    except Exception:
        pos = nx.multipartite_layout(tree, subset_key="layer")

    figure_width = max(14, 2.3 * len(routes) + 8)
    figure_height = max(8, 1.15 * (max(len(route) for route in routes) + 2))
    plt.figure(figsize=(figure_width, figure_height))
    nx.draw_networkx_nodes(
        tree,
        pos,
        node_color=colors[:len(tree.nodes())],
        node_size=4800,
        edgecolors="black",
        linewidths=1.4
    )
    nx.draw_networkx_edges(tree, pos, arrows=True, arrowsize=22, width=2.1)
    nx.draw_networkx_labels(tree, pos, labels=labels, font_size=9, font_weight="bold")

    plt.title("Arbre des tournees construites par la solution PLNE", fontsize=13, fontweight="bold")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    show_or_close_current_figure()

def draw_calculation_tree(status, objective_value, selected_arcs, routes, output_file):
    """Affiche un arbre qui explique les etapes de calcul du modele PLNE."""
    graph = nx.DiGraph()
    labels = {}
    colors = {}
    pos = {}

    x_count = len(V) * (len(V) - 1) * m
    y_count = len(N) * m
    u_count = len(N) * m
    affectation_count = len(N)
    flow_count = 2 * len(N) * m
    depot_count = 2 * m
    balance_count = 2 * m
    mtz_count = len(N) * (len(N) - 1) * m
    selected_count = len(selected_arcs)

    route_lines = []
    for idx, route in enumerate(routes, start=1):
        route_lines.append(
            f"E{idx}: {len(route) - 2} hackathons | cout {route_cost(route)}"
        )

    arc_lines = []
    for k, i, j in selected_arcs[:12]:
        arc_lines.append(f"E{k + 1}: {names[i]} -> {names[j]} = {c[i][j]}")
    if len(selected_arcs) > 12:
        arc_lines.append(f"... + {len(selected_arcs) - 12} arcs")

    def add_node(node_id, layer, row, label, color):
        graph.add_node(node_id)
        labels[node_id] = textwrap.fill(label, width=34)
        colors[node_id] = color
        pos[node_id] = (layer, -row)

    add_node(
        "data",
        0,
        1.5,
        f"1. Donnees\nDepot: FST\nHackathons: {len(N)}\nEtudiants: {m}\nDistances c[i][j]",
        "#e8f4ff"
    )
    add_node(
        "sets",
        1,
        0,
        f"2. Ensembles\nV = depot + hackathons = {len(V)} noeuds\nN = hackathons = {len(N)}\nK = etudiants = {m}",
        "#f3f0ff"
    )
    add_node(
        "vars_x",
        2,
        -1.2,
        f"3a. Variables x[i,j,k]\n1 si l'etudiant k prend l'arc i -> j\nNombre: {x_count}",
        "#fff4d6"
    )
    add_node(
        "vars_y",
        2,
        1.5,
        f"3b. Variables y[j,k]\n1 si l'etudiant k visite le hackathon j\nNombre: {y_count}",
        "#fff4d6"
    )
    add_node(
        "vars_u",
        2,
        4.2,
        f"3c. Variables u[i,k]\nOrdre de visite MTZ\nElles evitent les sous-tournees\nNombre: {u_count}",
        "#fff4d6"
    )
    add_node(
        "objective",
        3,
        1.5,
        "4. Fonction objectif\nMinimiser la distance totale\nSomme c[i][j] * x[i,j,k]",
        "#e9ffe8"
    )
    add_node(
        "constraints_visit",
        4,
        -1.5,
        f"5a. Affectation\nChaque hackathon est donne a un seul etudiant\nContraintes: {affectation_count}",
        "#ffecec"
    )
    add_node(
        "constraints_flow",
        4,
        1.0,
        f"5b. Flux\nSi y[j,k]=1 alors l'etudiant k entre et sort de j\nContraintes: {flow_count}",
        "#ffecec"
    )
    add_node(
        "constraints_depot",
        4,
        3.5,
        f"5c. Depot\nChaque etudiant part une fois de FST et revient une fois\nContraintes: {depot_count}",
        "#ffecec"
    )
    add_node(
        "constraints_balance",
        5,
        0,
        f"5d. Equilibrage\n{MIN_HACKATHONS_PAR_ETUDIANT} <= hackathons par etudiant <= {MAX_HACKATHONS_PAR_ETUDIANT}\nContraintes: {balance_count}",
        "#ffecec"
    )
    add_node(
        "constraints_mtz",
        5,
        3.0,
        f"5e. MTZ\nInterdit les cycles separes du depot\nContraintes: {mtz_count}",
        "#ffecec"
    )
    add_node(
        "solver",
        6,
        1.5,
        f"6. Resolution CBC\nStatut: {status}\nContraintes totales: {len(model.constraints)}\nVariables totales: {len(model.variables())}",
        "#edf7ed"
    )
    add_node(
        "arcs",
        7,
        0,
        f"7. Arcs choisis\n{selected_count} arcs avec x=1\n" + "\n".join(arc_lines),
        "#eaf7ff"
    )
    add_node(
        "routes",
        7,
        3.0,
        "8. Reconstruction des tournees\n" + "\n".join(route_lines),
        "#eaf7ff"
    )
    add_node(
        "result",
        8,
        1.5,
        f"9. Resultat final\nCout total optimal = {objective_value}\nSolution sauvegardee dans results/PL",
        "#dcfce7"
    )

    edges = [
        ("data", "sets"),
        ("sets", "vars_x"),
        ("sets", "vars_y"),
        ("sets", "vars_u"),
        ("vars_x", "objective"),
        ("vars_y", "objective"),
        ("vars_u", "objective"),
        ("objective", "constraints_visit"),
        ("objective", "constraints_flow"),
        ("objective", "constraints_depot"),
        ("constraints_visit", "constraints_balance"),
        ("constraints_flow", "constraints_balance"),
        ("constraints_depot", "constraints_mtz"),
        ("constraints_balance", "solver"),
        ("constraints_mtz", "solver"),
        ("solver", "arcs"),
        ("solver", "routes"),
        ("arcs", "result"),
        ("routes", "result"),
    ]
    graph.add_edges_from(edges)

    node_colors = [colors[node] for node in graph.nodes()]

    plt.figure(figsize=(23, 13))
    nx.draw_networkx_nodes(
        graph,
        pos,
        node_color=node_colors,
        node_size=9800,
        edgecolors="#333333",
        linewidths=1.5
    )
    nx.draw_networkx_edges(
        graph,
        pos,
        arrows=True,
        arrowsize=22,
        width=2.0,
        edge_color="#555555",
        connectionstyle="arc3,rad=0.04"
    )
    nx.draw_networkx_labels(
        graph,
        pos,
        labels=labels,
        font_size=8,
        font_weight="bold",
        verticalalignment="center"
    )

    plt.title(
        "Arbre explicatif du calcul PLNE : variables, contraintes, resolution et solution",
        fontsize=16,
        fontweight="bold"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_file, dpi=220)
    show_or_close_current_figure()

# =========================================================
# Création du modèle PLNE
# =========================================================

model = LpProblem("mTSP", LpMinimize)
K = list(range(m))

# Variables binaires x_ijk : l'etudiant k emprunte l'arc i -> j
x = {
    (i, j, k): LpVariable(f"x_{i}_{j}_{k}", cat="Binary")
    for i in V for j in V for k in K if i != j
}

# y_jk = 1 si l'etudiant k visite le hackathon j
y = {
    (j, k): LpVariable(f"y_{j}_{k}", cat="Binary")
    for j in N for k in K
}

# Variables MTZ
u = {
    (i, k): LpVariable(f"u_{i}_{k}", lowBound=1, upBound=p)
    for i in N for k in K
}

# =========================================================
# Fonction objectif
# =========================================================

model += lpSum(c[i][j] * x[i, j, k] for i in V for j in V for k in K if i != j)

# =========================================================
# Contraintes
# =========================================================

# Chaque hackathon est attribue a un seul etudiant
for j in N:
    model += lpSum(y[j, k] for k in K) == 1, f"Affectation_{j}"

# Conservation du flux pour chaque etudiant et chaque hackathon visite
for k in K:
    for j in N:
        model += lpSum(x[i, j, k] for i in V if i != j) == y[j, k], f"Entree_{j}_{k}"
        model += lpSum(x[j, i, k] for i in V if i != j) == y[j, k], f"Sortie_{j}_{k}"

# Chaque etudiant demarre du depot et y revient une seule fois
for k in K:
    model += lpSum(x[0, j, k] for j in N) == 1, f"DepartDepot_{k}"
    model += lpSum(x[j, 0, k] for j in N) == 1, f"RetourDepot_{k}"

# Equilibrage : chaque etudiant visite entre 1 et 3 hackathons
for k in K:
    model += (
        lpSum(y[j, k] for j in N) >= MIN_HACKATHONS_PAR_ETUDIANT,
        f"MinHackathons_{k}"
    )
    model += (
        lpSum(y[j, k] for j in N) <= MAX_HACKATHONS_PAR_ETUDIANT,
        f"MaxHackathons_{k}"
    )

# Contraintes MTZ par etudiant pour eliminer les sous-tournees
for k in K:
    for i in N:
        for j in N:
            if i != j:
                model += u[i, k] - u[j, k] + p * x[i, j, k] <= p - 1, f"MTZ_{i}_{j}_{k}"

# =========================================================
# Résolution
# =========================================================

solver = PULP_CBC_CMD(msg=False, logPath=str(SOLVER_LOG_FILE))
model.solve(solver)

print("=========================================================")
print("STATUT DU MODELE")
print("=========================================================")
print("Nombre d'étudiants =", m)
status = LpStatus[model.status]
objective_value = value(model.objective)
print("Statut :", status)
print("Coût total optimal =", objective_value)

# =========================================================
# Extraction des arcs sélectionnés
# =========================================================

selected_arcs = []
for k in K:
    for i in V:
        for j in V:
            if i != j and value(x[i, j, k]) is not None and value(x[i, j, k]) > 0.5:
                selected_arcs.append((k, i, j))

print("\n=========================================================")
print("ARCS SELECTIONNES")
print("=========================================================")
for k, i, j in selected_arcs:
    print(f"Étudiant {k + 1} : {names[i]} -> {names[j]}   (coût = {c[i][j]})")

# =========================================================
# Reconstruction des tournées
# =========================================================

routes = []

# les arcs qui partent du dépôt donnent le début de la tournée de chaque étudiant
for k in K:
    starts = [j for j in N if value(x[0, j, k]) is not None and value(x[0, j, k]) > 0.5]
    if not starts:
        continue

    start = starts[0]
    route = [0, start]
    current = start

    while current != 0:
        next_nodes = [
            j for j in V
            if j != current
            and value(x[current, j, k]) is not None
            and value(x[current, j, k]) > 0.5
        ]
        if not next_nodes:
            break

        nxt = next_nodes[0]
        route.append(nxt)
        current = nxt

        if current == 0:
            break

    route = close_route_if_needed(route)
    routes.append(route)

print("\n=========================================================")
print("TOURNEES TROUVEES")
print("=========================================================")
for idx, route in enumerate(routes, start=1):
    route_names = " -> ".join(names[node] for node in route)
    print(f"Étudiant {idx} : {route_names}")
    print(f"Hackathons    : {len(route) - 2}")
    print(f"Coût          : {route_cost(route)}\n")

# =========================================================
# Visualisation du graphe de solution
# chaque étudiant a une couleur différente
# =========================================================

G = nx.DiGraph()

for node in V:
    G.add_node(node)

for _, i, j in selected_arcs:
    G.add_edge(i, j, weight=c[i][j])

# Positions schematiques lisibles: elles gardent la geographie generale,
# mais separent les noeuds proches comme FST et INSAT.
pos = {
    0: (0.0, 2.7),    # FST
    1: (1.0, 3.05),   # INSAT
    2: (-1.4, 4.05),  # FSB Bizerte
    3: (2.7, 1.35),   # ISSATSO
    4: (2.9, -0.55),  # Sfax
    5: (-2.55, -1.4), # ISET Gafsa
    6: (-3.2, 2.15),  # Jendouba
    7: (3.7, 2.55),   # ISET Nabeul
    8: (0.7, -2.35),  # Faculté des Sciences de Gabès
}

# Couleurs de base
base_colors = [
    "#2563eb", "#dc2626", "#f59e0b", "#7c3aed", "#0891b2",
    "#4d7c0f", "#be185d", "#92400e", "#0f766e", "#a16207"
]

if m > len(base_colors):
    raise ValueError("Pas assez de couleurs définies pour ce nombre d'étudiants.")

student_colors = base_colors[:m]

# Associer chaque nœud à l'étudiant qui le visite
node_owner = {}
for idx, route in enumerate(routes, start=1):
    for node in route:
        if node != 0:
            node_owner[node] = idx

# Couleurs des nœuds
node_colors = []
for node in G.nodes():
    if node == 0:
        node_colors.append("#16a34a")
    else:
        student_id = node_owner.get(node, None)
        if student_id is not None:
            node_colors.append(student_colors[student_id - 1])
        else:
            node_colors.append("lightgray")

plt.figure(figsize=(20, 13))

# Nœuds
nx.draw_networkx_nodes(
    G,
    pos,
    node_color=node_colors,
    node_size=9400,
    edgecolors="#111827",
    linewidths=2.2,
    alpha=0.96
)

# Labels
label_pos = pos
nx.draw_networkx_labels(
    G,
    label_pos,
    labels=wrapped_labels(width=12),
    font_size=10,
    font_weight="bold",
    font_color="black",
    bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#111827", "alpha": 0.92}
)

# Dessin des arcs étudiant par étudiant
for idx, route in enumerate(routes, start=1):
    color = student_colors[idx - 1]
    route_edges = [(route[k], route[k + 1]) for k in range(len(route) - 1)]

    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=route_edges,
        edge_color=color,
        width=5.2,
        arrows=True,
        arrowsize=32,
        connectionstyle=f"arc3,rad={0.08 + 0.04 * idx}"
    )

# Affichage des coûts sur les arcs
edge_labels = {(i, j): c[i][j] for (_, i, j) in selected_arcs}
nx.draw_networkx_edge_labels(
    G,
    pos,
    edge_labels=edge_labels,
    font_size=11,
    rotate=False,
    bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.92}
)

# Légende
legend_elements = [
    Line2D([0], [0], color="#16a34a", lw=0, marker='o', markerfacecolor="#16a34a",
           markeredgecolor="#111827", markersize=14, label='Dépôt : FST')
]

for idx in range(len(routes)):
    legend_elements.append(
        Line2D([0], [0], color=student_colors[idx], lw=3, label=f'Étudiant {idx + 1}')
    )

plt.legend(handles=legend_elements, loc="upper right", fontsize=12)

plt.title(f"Visualisation de la solution optimale mTSP (PLNE) - m = {m}", fontsize=14, fontweight="bold")
plt.axis("off")
plt.margins(0.12)
plt.tight_layout()
plt.savefig(SOLUTION_IMAGE_FILE, dpi=200)
show_or_close_current_figure()

# =========================================================
# Sauvegarde des resultats et visualisations d'evolution
# =========================================================

RESULT_FILE.write_text(
    build_result_text(status, objective_value, selected_arcs, routes),
    encoding="utf-8"
)

draw_routes_tree(routes, TREE_IMAGE_FILE)
draw_calculation_tree(status, objective_value, selected_arcs, routes, CALCULATION_TREE_IMAGE_FILE)
save_evolution_plot(SOLVER_LOG_FILE, EVOLUTION_IMAGE_FILE)

print("\n=========================================================")
print("FICHIERS RESULTATS")
print("=========================================================")
print(f"Resultat texte    : {RESULT_FILE}")
print(f"Log solveur       : {SOLVER_LOG_FILE}")
print(f"Graphe solution   : {SOLUTION_IMAGE_FILE}")
print(f"Arbre des tournees: {TREE_IMAGE_FILE}")
print(f"Arbre du calcul   : {CALCULATION_TREE_IMAGE_FILE}")
print(f"Evolution solveur : {EVOLUTION_IMAGE_FILE}")
