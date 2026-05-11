from copy import deepcopy
from pathlib import Path
import math
import os
import textwrap

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from pulp import (
    LpBinary,
    LpContinuous,
    LpMinimize,
    LpProblem,
    LpStatus,
    LpVariable,
    PULP_CBC_CMD,
    lpSum,
    value,
)

# =========================================================
# Donnees du probleme
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results" / "BB"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULT_FILE = RESULTS_DIR / "BB_result.txt"
TREE_IMAGE_FILE = RESULTS_DIR / "BB_arbre_calcul.png"
SOLUTION_IMAGE_FILE = RESULTS_DIR / "BB_solution.png"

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

V = list(names.keys())
N = [node for node in V if node != 0]
DEPOT = 0
MIN_HACKATHONS_PAR_ETUDIANT = 1
MAX_HACKATHONS_PAR_ETUDIANT = 3
EPS = 1e-5

# On garde l'image lisible comme un arbre de cours Branch & Bound.
# Chaque noeud affiche correspond bien a une relaxation LP resolue.
MAX_BNB_NODES = 45
MAX_NODES_TO_DRAW = 45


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


def variable_label(var_ref):
    var_type, key = var_ref
    if var_type == "y":
        city, student = key
        return f"y[{names[city]}, E{student + 1}]"

    i, j, student = key
    return f"x[{names[i]} -> {names[j]}, E{student + 1}]"


def short_fixings(fixings, max_items=4):
    if not fixings:
        return "Aucune"

    parts = []
    for var_ref, fixed_value in fixings[-max_items:]:
        parts.append(f"{variable_label(var_ref)} = {fixed_value}")
    if len(fixings) > max_items:
        parts.insert(0, "...")
    return "\n".join(parts)


# =========================================================
# Modele PLNE / relaxation lineaire
# =========================================================

def create_mtsp_model(num_students, fixings=None, binary=False):
    """Cree le modele mTSP. En B&B, binary=False donne la relaxation LP."""
    fixings = fixings or []
    K = list(range(num_students))
    p = len(N)
    category = LpBinary if binary else LpContinuous

    model = LpProblem("mTSP_Branch_and_Bound", LpMinimize)

    x = {
        (i, j, k): LpVariable(f"x_{i}_{j}_{k}", lowBound=0, upBound=1, cat=category)
        for i in V for j in V for k in K if i != j
    }

    y = {
        (j, k): LpVariable(f"y_{j}_{k}", lowBound=0, upBound=1, cat=category)
        for j in N for k in K
    }

    u = {
        (i, k): LpVariable(f"u_{i}_{k}", lowBound=1, upBound=p, cat=LpContinuous)
        for i in N for k in K
    }

    model += lpSum(c[i][j] * x[i, j, k] for i in V for j in V for k in K if i != j)

    for j in N:
        model += lpSum(y[j, k] for k in K) == 1, f"Affectation_{j}"

    for k in K:
        for j in N:
            model += lpSum(x[i, j, k] for i in V if i != j) == y[j, k], f"Entree_{j}_{k}"
            model += lpSum(x[j, i, k] for i in V if i != j) == y[j, k], f"Sortie_{j}_{k}"

        model += lpSum(x[DEPOT, j, k] for j in N) == 1, f"DepartDepot_{k}"
        model += lpSum(x[j, DEPOT, k] for j in N) == 1, f"RetourDepot_{k}"

        model += (
            lpSum(y[j, k] for j in N) >= MIN_HACKATHONS_PAR_ETUDIANT,
            f"MinHackathons_{k}",
        )
        model += (
            lpSum(y[j, k] for j in N) <= MAX_HACKATHONS_PAR_ETUDIANT,
            f"MaxHackathons_{k}",
        )

    for k in K:
        for i in N:
            for j in N:
                if i != j:
                    model += u[i, k] - u[j, k] + p * x[i, j, k] <= p - 1, f"MTZ_{i}_{j}_{k}"

    for var_ref, fixed_value in fixings:
        var_type, key = var_ref
        if var_type == "y":
            model += y[key] == fixed_value, f"Fix_y_{key}_{fixed_value}_{len(model.constraints)}"
        else:
            model += x[key] == fixed_value, f"Fix_x_{key}_{fixed_value}_{len(model.constraints)}"

    return model, x, y


def solve_lp_node(num_students, fixings):
    model, x, y = create_mtsp_model(num_students, fixings=fixings, binary=False)
    solver = PULP_CBC_CMD(msg=False)
    model.solve(solver)
    return model, x, y


def solve_integer_model(num_students):
    model, x, y = create_mtsp_model(num_students, binary=True)
    solver = PULP_CBC_CMD(msg=False)
    model.solve(solver)
    status = LpStatus[model.status]
    if status != "Optimal":
        return math.inf, None
    return value(model.objective), reconstruct_routes(x, num_students)


def variable_value(var):
    result = value(var)
    if result is None:
        return 0.0
    return result


def is_fractional(number):
    return EPS < number < 1 - EPS


def choose_branch_variable(x, y):
    """Choisit une variable fractionnaire, priorite aux affectations y."""
    candidates = []

    for key, var in y.items():
        val = variable_value(var)
        if is_fractional(val):
            candidates.append((abs(val - 0.5), ("y", key), val))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1], candidates[0][2]

    for key, var in x.items():
        val = variable_value(var)
        if is_fractional(val):
            candidates.append((abs(val - 0.5), ("x", key), val))

    if not candidates:
        return None, None

    candidates.sort(key=lambda item: item[0])
    return candidates[0][1], candidates[0][2]


def reconstruct_routes(x, num_students):
    routes = []

    for k in range(num_students):
        route = [DEPOT]
        current = DEPOT
        visited_arcs = set()

        while True:
            next_node = None
            for j in V:
                if current != j and (current, j, k) in x:
                    if variable_value(x[current, j, k]) > 0.5:
                        next_node = j
                        break

            if next_node is None:
                break

            arc = (current, next_node)
            if arc in visited_arcs:
                break

            visited_arcs.add(arc)
            route.append(next_node)

            if next_node == DEPOT:
                break

            current = next_node

        routes.append(route)

    return routes


def selected_arcs_from_routes(routes):
    arcs = []
    for k, route in enumerate(routes):
        for index in range(len(route) - 1):
            arcs.append((k, route[index], route[index + 1]))
    return arcs


# =========================================================
# Arbre Branch and Bound
# =========================================================

tree_nodes = []
tree_edges = []
node_counter = 0
best_cost = math.inf
best_routes = None
best_leaf_id = None
search_stopped_by_limit = False


def add_tree_node(parent_id, depth, fixings, decision, status, lb=None, branch_var=None, branch_value=None):
    global node_counter

    node_id = node_counter
    node_counter += 1

    tree_nodes.append({
        "id": node_id,
        "parent": parent_id,
        "depth": depth,
        "fixings": deepcopy(fixings),
        "decision": decision,
        "status": status,
        "lb": lb,
        "branch_var": branch_var,
        "branch_value": branch_value,
    })

    if parent_id is not None:
        tree_edges.append((parent_id, node_id))

    return node_id


def update_tree_node(node_id, status, lb=None, branch_var=None, branch_value=None):
    node = tree_nodes[node_id]
    node["status"] = status
    if lb is not None:
        node["lb"] = lb
    if branch_var is not None:
        node["branch_var"] = branch_var
    if branch_value is not None:
        node["branch_value"] = branch_value


def branch_and_bound_plne(num_students, fixings=None, depth=0, parent_id=None, decision="Racine"):
    global best_cost, best_routes, best_leaf_id, search_stopped_by_limit

    fixings = fixings or []

    if len(tree_nodes) >= MAX_BNB_NODES:
        search_stopped_by_limit = True
        return

    current_id = add_tree_node(
        parent_id=parent_id,
        depth=depth,
        fixings=fixings,
        decision=decision,
        status="solving",
    )

    model, x, y = solve_lp_node(num_students, fixings)
    status = LpStatus[model.status]

    if status not in ("Optimal", "Integer Feasible"):
        update_tree_node(current_id, "infeasible")
        return

    lb = value(model.objective)
    if lb is None:
        update_tree_node(current_id, "infeasible")
        return

    if lb >= best_cost - EPS:
        update_tree_node(current_id, "pruned_bound", lb=lb)
        return

    branch_var, branch_value = choose_branch_variable(x, y)

    if branch_var is None:
        routes = reconstruct_routes(x, num_students)
        candidate_cost = total_cost(routes)

        if candidate_cost < best_cost:
            best_cost = candidate_cost
            best_routes = routes
            best_leaf_id = current_id

        update_tree_node(current_id, "integer_solution", lb=candidate_cost)
        return

    update_tree_node(
        current_id,
        "branch",
        lb=lb,
        branch_var=branch_var,
        branch_value=branch_value,
    )

    # Pour une variable binaire fractionnaire v, on cree deux sous-problemes :
    # v = 0 puis v = 1.
    for fixed_value in (0, 1):
        child_fixings = fixings + [(branch_var, fixed_value)]
        child_decision = f"{variable_label(branch_var)} = {fixed_value}"
        branch_and_bound_plne(
            num_students,
            fixings=child_fixings,
            depth=depth + 1,
            parent_id=current_id,
            decision=child_decision,
        )


def branch_and_bound_plne_by_level(num_students):
    """Explore les sous-problemes par niveau pour produire un arbre lisible."""
    global search_stopped_by_limit, best_cost, best_routes, best_leaf_id

    queue = [(None, 0, [], "Racine")]

    while queue and len(tree_nodes) < MAX_BNB_NODES:
        parent_id, depth, fixings, decision = queue.pop(0)

        current_id = add_tree_node(
            parent_id=parent_id,
            depth=depth,
            fixings=fixings,
            decision=decision,
            status="solving",
        )

        model, x, y = solve_lp_node(num_students, fixings)
        status = LpStatus[model.status]

        if status not in ("Optimal", "Integer Feasible"):
            update_tree_node(current_id, "infeasible")
            continue

        lb = value(model.objective)
        if lb is None:
            update_tree_node(current_id, "infeasible")
            continue

        if lb >= best_cost - EPS:
            update_tree_node(current_id, "pruned_bound", lb=lb)
            continue

        branch_var, branch_value = choose_branch_variable(x, y)

        if branch_var is None:
            routes = reconstruct_routes(x, num_students)
            candidate_cost = total_cost(routes)

            if candidate_cost < best_cost:
                best_cost = candidate_cost
                best_routes = routes
                best_leaf_id = current_id

            update_tree_node(current_id, "integer_solution", lb=candidate_cost)
            continue

        update_tree_node(
            current_id,
            "branch",
            lb=lb,
            branch_var=branch_var,
            branch_value=branch_value,
        )

        for fixed_value in (0, 1):
            child_fixings = fixings + [(branch_var, fixed_value)]
            child_decision = f"{variable_label(branch_var)} = {fixed_value}"
            queue.append((current_id, depth + 1, child_fixings, child_decision))

    if queue:
        search_stopped_by_limit = True


def solve_mtsp_branch_and_bound(num_students):
    global tree_nodes, tree_edges, node_counter, best_cost, best_routes, best_leaf_id
    global search_stopped_by_limit

    if num_students <= 0:
        raise ValueError("Le nombre d'etudiants doit etre strictement positif.")

    if num_students > len(N):
        raise ValueError("Impossible : plus d'etudiants que de hackathons.")

    if len(N) > num_students * MAX_HACKATHONS_PAR_ETUDIANT:
        raise ValueError(
            "Impossible avec l'equilibrage : "
            f"{num_students} etudiants peuvent visiter au maximum "
            f"{num_students * MAX_HACKATHONS_PAR_ETUDIANT} hackathons."
        )

    tree_nodes = []
    tree_edges = []
    node_counter = 0
    best_cost = math.inf
    best_routes = None
    best_leaf_id = None
    search_stopped_by_limit = False

    # Une borne superieure initiale accelere les coupes. Elle vient du PLNE
    # entier, puis l'arbre ci-dessous montre les relaxations LP et branchements.
    integer_cost, integer_routes = solve_integer_model(num_students)
    if integer_routes is not None:
        best_cost = integer_cost
        best_routes = integer_routes

    branch_and_bound_plne_by_level(num_students)
    return best_cost, best_routes, len(tree_nodes)


# =========================================================
# Visualisations
# =========================================================

def node_style(node):
    status = node["status"]
    if node["id"] == best_leaf_id:
        return "#0f7f31", "#dcfce7", 3.0
    if status == "integer_solution":
        return "#1f77b4", "#eaf4ff", 2.2
    if status == "branch":
        return "#5b5b5b", "#ffffff", 1.5
    if status == "pruned_bound":
        return "#c62828", "#ffecec", 1.8
    if status == "infeasible":
        return "#ef8a00", "#fff4de", 1.8
    return "#555555", "#f4f4f4", 1.5


def node_label(node):
    lines = [f"SP {node['id']}"]
    lines.append(f"Decision:\n{node['decision']}")

    if node["lb"] is not None:
        lines.append(f"Borne LP = {node['lb']:.2f}")

    if node["branch_var"] is not None:
        lines.append(f"Branch sur:")
        lines.append(variable_label(node["branch_var"]))
        lines.append(f"valeur LP = {node['branch_value']:.3f}")

    status_text = {
        "branch": "Fractionnaire",
        "integer_solution": "Solution entiere",
        "pruned_bound": "Coupe: borne",
        "infeasible": "Coupe: infaisable",
        "solving": "Resolution LP",
        "limit": "Arret affichage",
    }.get(node["status"], node["status"])
    lines.append(status_text)

    return "\n".join(lines)


def best_path_nodes():
    if best_leaf_id is None:
        return set()

    node_map = {node["id"]: node for node in tree_nodes}
    path = set()
    current = best_leaf_id

    while current is not None:
        path.add(current)
        current = node_map[current]["parent"]

    return path


def draw_branch_and_bound_tree(output_file):
    graph = nx.DiGraph()
    visible_nodes = tree_nodes[:MAX_NODES_TO_DRAW]
    visible_ids = {node["id"] for node in visible_nodes}
    visible_edges = [(a, b) for a, b in tree_edges if a in visible_ids and b in visible_ids]

    for node in visible_nodes:
        graph.add_node(node["id"], depth=node["depth"])
    graph.add_edges_from(visible_edges)

    children = {node["id"]: [] for node in visible_nodes}
    for parent, child in visible_edges:
        children[parent].append(child)

    next_leaf_x = 0
    pos = {}

    def assign_position(node_id, depth):
        nonlocal next_leaf_x

        node_children = children.get(node_id, [])
        if not node_children:
            x_pos = next_leaf_x
            next_leaf_x += 1
        else:
            child_x_positions = [assign_position(child, depth + 1) for child in node_children]
            x_pos = sum(child_x_positions) / len(child_x_positions)

        pos[node_id] = (x_pos, -depth)
        return x_pos

    if visible_nodes:
        assign_position(visible_nodes[0]["id"], 0)

    path = best_path_nodes()
    labels = {}
    node_colors = []
    edge_colors = []
    edge_widths = []
    border_colors = []
    line_widths = []

    for node in visible_nodes:
        border, fill, line_width = node_style(node)
        if node["id"] in path:
            border, fill, line_width = "#0f7f31", "#dcfce7", 3.2
        labels[node["id"]] = node_label(node)
        node_colors.append(fill)
        border_colors.append(border)
        line_widths.append(line_width)

    for a, b in visible_edges:
        if a in path and b in path:
            edge_colors.append("#0f7f31")
            edge_widths.append(3.0)
        else:
            edge_colors.append("#777777")
            edge_widths.append(1.4)

    leaf_count = max(1, next_leaf_x)
    max_depth = max(node["depth"] for node in visible_nodes)
    width = max(18, min(46, 2.3 * leaf_count + 6))
    height = max(10, min(40, 2.1 * max_depth + 4))
    plt.figure(figsize=(width, height))

    nx.draw_networkx_nodes(
        graph,
        pos,
        node_color=node_colors,
        edgecolors=border_colors,
        linewidths=line_widths,
        node_size=7000,
    )
    nx.draw_networkx_edges(
        graph,
        pos,
        edge_color=edge_colors,
        width=edge_widths,
        arrows=True,
        arrowsize=20,
    )
    nx.draw_networkx_labels(
        graph,
        pos,
        labels=labels,
        font_size=7,
        font_weight="bold",
    )

    title = "Arbre Branch & Bound du PLNE : chaque noeud = une relaxation lineaire resolue"
    if len(tree_nodes) > MAX_NODES_TO_DRAW:
        title += f" | affichage limite aux {MAX_NODES_TO_DRAW} premiers noeuds sur {len(tree_nodes)}"
    elif search_stopped_by_limit:
        title += f" | arbre limite a {MAX_BNB_NODES} noeuds pour garder la figure lisible"

    plt.title(title, fontsize=14, fontweight="bold")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_file, dpi=220)
    show_or_close_current_figure()


def draw_solution(routes, output_file):
    graph = nx.DiGraph()
    for node in V:
        graph.add_node(node)

    selected_arcs = selected_arcs_from_routes(routes)
    for _, i, j in selected_arcs:
        graph.add_edge(i, j, weight=c[i][j])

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
    colors = ["#2563eb", "#dc2626", "#f59e0b", "#7c3aed", "#0891b2", "#4d7c0f", "#be185d", "#92400e"]
    student_colors = colors[:len(routes)]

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

    edge_labels = {(i, j): c[i][j] for _, i, j in selected_arcs}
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
    plt.title("Solution trouvee par Branch & Bound PLNE", fontsize=14, fontweight="bold")
    plt.axis("off")
    plt.margins(0.12)
    plt.tight_layout()
    plt.savefig(output_file, dpi=220)
    show_or_close_current_figure()


def write_result_file(num_students, cost, routes):
    lines = [
        "=========================================================",
        "RESULTAT BRANCH AND BOUND SUR PLNE",
        "=========================================================",
        f"Nombre d'etudiants : {num_students}",
        f"Equilibrage        : {MIN_HACKATHONS_PAR_ETUDIANT} a {MAX_HACKATHONS_PAR_ETUDIANT} hackathons par etudiant",
        f"Noeuds explores    : {len(tree_nodes)}",
        f"Limite arbre       : {MAX_BNB_NODES} noeuds",
        f"Meilleur cout      : {cost}",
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
        f"Arbre Branch & Bound : {TREE_IMAGE_FILE}",
        f"Graphe solution      : {SOLUTION_IMAGE_FILE}",
    ])

    RESULT_FILE.write_text("\n".join(lines), encoding="utf-8")


# =========================================================
# Programme principal
# =========================================================

if __name__ == "__main__":
    m = int(input("Donnez le nombre d'etudiants : "))

    try:
        cost, routes, explored = solve_mtsp_branch_and_bound(m)

        print("\n========== RESULTAT ==========")
        print(f"Nombre d'etudiants : {m}")
        print(f"Noeuds explores    : {explored}")

        if routes is None:
            print("Aucune solution faisable trouvee.")
        else:
            print(f"Meilleur cout      : {cost}\n")
            for index, route in enumerate(routes, start=1):
                print(f"Etudiant {index} : {pretty_route(route)}")
                print(f"Hackathons  : {len(route) - 2}")
                print(f"Cout        : {route_cost(route)}\n")

            draw_solution(routes, SOLUTION_IMAGE_FILE)

        draw_branch_and_bound_tree(TREE_IMAGE_FILE)
        write_result_file(m, cost, routes)

        print("========== FICHIERS ==========")
        print(f"Resultat texte       : {RESULT_FILE}")
        print(f"Arbre Branch & Bound : {TREE_IMAGE_FILE}")
        print(f"Graphe solution      : {SOLUTION_IMAGE_FILE}")

    except ValueError as error:
        print("\nErreur :", error)
