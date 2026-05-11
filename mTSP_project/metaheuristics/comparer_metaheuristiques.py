import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import Algo_genetic as genetic
import Recuit_simule as simulated_annealing
import tabou
from arbres_etapes_metaheuristiques import generate_all_step_trees


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results" / "comparaisons" / "metaheuristiques"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILE = RESULTS_DIR / "metaheuristiques_comparaison.csv"
TEXT_FILE = RESULTS_DIR / "metaheuristiques_comparaison.txt"
DASHBOARD_FILE = RESULTS_DIR / "metaheuristiques_dashboard.png"
COSTS_FILE = RESULTS_DIR / "metaheuristiques_couts.png"
TIMES_FILE = RESULTS_DIR / "metaheuristiques_temps.png"
CONVERGENCE_FILE = RESULTS_DIR / "metaheuristiques_convergence.png"
TABLE_FILE = RESULTS_DIR / "metaheuristiques_tableau.png"


ALGORITHMS = [
    {
        "key": "GA",
        "name": "Algorithme genetique",
        "solve": genetic.solve_mtsp_genetic,
        "draw_solution": genetic.draw_solution,
        "draw_convergence": genetic.draw_convergence,
        "draw_evolution": genetic.draw_evolution_tree,
        "write_result": genetic.write_result_file,
        "solution_file": genetic.SOLUTION_IMAGE_FILE,
        "convergence_file": genetic.CONVERGENCE_IMAGE_FILE,
        "evolution_file": genetic.EVOLUTION_IMAGE_FILE,
        "result_file": genetic.RESULT_FILE,
        "history_x": "generation",
        "history_best": "best",
    },
    {
        "key": "SA",
        "name": "Recuit simule",
        "solve": simulated_annealing.solve_mtsp_simulated_annealing,
        "draw_solution": simulated_annealing.draw_solution,
        "draw_convergence": simulated_annealing.draw_convergence,
        "draw_evolution": simulated_annealing.draw_evolution,
        "write_result": simulated_annealing.write_result_file,
        "solution_file": simulated_annealing.SOLUTION_IMAGE_FILE,
        "convergence_file": simulated_annealing.CONVERGENCE_IMAGE_FILE,
        "evolution_file": simulated_annealing.EVOLUTION_IMAGE_FILE,
        "result_file": simulated_annealing.RESULT_FILE,
        "history_x": "iteration",
        "history_best": "best",
    },
    {
        "key": "Tabou",
        "name": "Recherche tabou",
        "solve": tabou.solve_mtsp_tabu,
        "draw_solution": tabou.draw_solution,
        "draw_convergence": tabou.draw_convergence,
        "draw_evolution": tabou.draw_evolution,
        "write_result": tabou.write_result_file,
        "solution_file": tabou.SOLUTION_IMAGE_FILE,
        "convergence_file": tabou.CONVERGENCE_IMAGE_FILE,
        "evolution_file": tabou.EVOLUTION_IMAGE_FILE,
        "result_file": tabou.RESULT_FILE,
        "history_x": "iteration",
        "history_best": "best",
    },
]


def parse_cost(text):
    patterns = [
        r"Cout total optimal\s*[:=]\s*([-+]?\d+(?:\.\d+)?)",
        r"Meilleur cout\s*[:=]\s*([-+]?\d+(?:\.\d+)?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            return float(match.group(1))
    return None


def read_best_exact_cost():
    candidates = [
        PROJECT_DIR / "results" / "PL" / "PLNE_result.txt",
        PROJECT_DIR / "results" / "DP" / "DP_result.txt",
        PROJECT_DIR / "results" / "BB" / "BB_result.txt",
    ]
    costs = []
    for path in candidates:
        if path.exists():
            cost = parse_cost(path.read_text(encoding="utf-8", errors="ignore"))
            if cost is not None:
                costs.append(cost)
    return min(costs) if costs else None


def route_costs(routes):
    return [genetic.route_cost(route) for route in routes]


def run_algorithm(algorithm, num_students):
    started = time.perf_counter()
    best_cost, routes, history, snapshots = algorithm["solve"](num_students)
    elapsed = time.perf_counter() - started

    algorithm["draw_solution"](routes, algorithm["solution_file"])
    algorithm["draw_convergence"](history, algorithm["convergence_file"])
    algorithm["draw_evolution"](snapshots, algorithm["evolution_file"])
    algorithm["write_result"](num_students, best_cost, routes, history)

    return {
        "key": algorithm["key"],
        "name": algorithm["name"],
        "status": "OK",
        "cost": best_cost,
        "time_seconds": elapsed,
        "iterations": len(history),
        "route_costs": route_costs(routes),
        "routes": routes,
        "history": history,
        "history_x": algorithm["history_x"],
        "history_best": algorithm["history_best"],
        "result_file": str(algorithm["result_file"]),
        "solution_file": str(algorithm["solution_file"]),
        "error": "",
    }


def compute_gaps(rows, exact_reference):
    valid_costs = [row["cost"] for row in rows if row["status"] == "OK"]
    best_meta = min(valid_costs) if valid_costs else None
    for row in rows:
        row["gap_best_meta_percent"] = None
        row["gap_exact_percent"] = None
        if best_meta and row["cost"] is not None:
            row["gap_best_meta_percent"] = 100.0 * (row["cost"] - best_meta) / best_meta
        if exact_reference and row["cost"] is not None:
            row["gap_exact_percent"] = 100.0 * (row["cost"] - exact_reference) / exact_reference
    return best_meta


def format_number(value, decimals=2):
    if value is None:
        return "-"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def write_csv(rows):
    fields = [
        "methode",
        "statut",
        "cout",
        "temps_secondes",
        "gap_vs_meilleur_meta_pourcent",
        "gap_vs_exact_pourcent",
        "iterations",
        "couts_tournees",
        "fichier_resultat",
        "fichier_solution",
        "erreur",
    ]
    with CSV_FILE.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "methode": row["name"],
                    "statut": row["status"],
                    "cout": format_number(row["cost"]),
                    "temps_secondes": f"{row['time_seconds']:.4f}",
                    "gap_vs_meilleur_meta_pourcent": format_number(row["gap_best_meta_percent"], decimals=4),
                    "gap_vs_exact_pourcent": format_number(row["gap_exact_percent"], decimals=4),
                    "iterations": row["iterations"],
                    "couts_tournees": " / ".join(format_number(value) for value in row["route_costs"]),
                    "fichier_resultat": row["result_file"],
                    "fichier_solution": row["solution_file"],
                    "erreur": row["error"],
                }
            )


def write_text_report(rows, num_students, best_meta, exact_reference, tree_paths):
    lines = [
        "=========================================================",
        "COMPARAISON DES METAHEURISTIQUES - mTSP",
        "=========================================================",
        f"Nombre d'etudiants : {num_students}",
        f"Meilleur cout metaheuristique : {format_number(best_meta)}",
        f"Reference exacte disponible   : {format_number(exact_reference)}",
        "",
        "METHODES",
        "---------------------------------------------------------",
    ]
    for row in rows:
        lines.append(
            f"{row['name']:<24} | statut={row['status']:<6} | "
            f"cout={format_number(row['cost']):>8} | "
            f"temps={row['time_seconds']:.3f}s | "
            f"iter={row['iterations']} | "
            f"gap exact={format_number(row['gap_exact_percent'])}%"
        )
        lines.append(f"  Couts par tournee : {' / '.join(format_number(value) for value in row['route_costs'])}")

    lines.extend(
        [
            "",
            "IMAGES DE COMPARAISON",
            "---------------------------------------------------------",
            f"Dashboard    : {DASHBOARD_FILE}",
            f"Couts        : {COSTS_FILE}",
            f"Temps        : {TIMES_FILE}",
            f"Convergence  : {CONVERGENCE_FILE}",
            f"Tableau      : {TABLE_FILE}",
            "",
            "ARBRES D'ETAPES",
            "---------------------------------------------------------",
        ]
    )
    for key, path in tree_paths.items():
        lines.append(f"{key:<5}: {path}")

    TEXT_FILE.write_text("\n".join(lines), encoding="utf-8")


def sample_series(x_values, y_values, max_points=900):
    if len(x_values) <= max_points:
        return x_values, y_values
    step = max(1, len(x_values) // max_points)
    return x_values[::step], y_values[::step]


def draw_cost_chart(rows, output_file):
    fig, ax = plt.subplots(figsize=(10, 6))
    best = min(row["cost"] for row in rows)
    bars = ax.bar(
        [row["key"] for row in rows],
        [row["cost"] for row in rows],
        color=["#16a34a" if row["cost"] == best else "#2563eb" for row in rows],
    )
    ax.bar_label(bars, labels=[format_number(row["cost"]) for row in rows], padding=4, fontweight="bold")
    ax.set_ylabel("Distance totale")
    ax.set_title("Comparaison des couts - metaheuristiques", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_file, dpi=220)
    plt.close(fig)


def draw_time_chart(rows, output_file):
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar([row["key"] for row in rows], [row["time_seconds"] for row in rows], color="#f59e0b")
    ax.bar_label(bars, labels=[f"{row['time_seconds']:.2f}s" for row in rows], padding=4, fontweight="bold")
    ax.set_ylabel("Temps d'execution (s)")
    ax.set_title("Comparaison des temps - metaheuristiques", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_file, dpi=220)
    plt.close(fig)


def normalized_progress(row):
    count = len(row["history"])
    if count <= 1:
        return [0.0] * count
    return [100.0 * index / (count - 1) for index in range(count)]


def draw_convergence_overlay(rows, output_file):
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = {"GA": "#2563eb", "SA": "#dc2626", "Tabou": "#7c3aed"}
    for row in rows:
        x_values = normalized_progress(row)
        y_values = [item[row["history_best"]] for item in row["history"]]
        x_values, y_values = sample_series(x_values, y_values)
        ax.plot(x_values, y_values, linewidth=2.3, label=row["key"], color=colors.get(row["key"], "#0891b2"))
    ax.set_title("Convergence comparee des metaheuristiques", fontweight="bold")
    ax.set_xlabel("Progression de la recherche (%)")
    ax.set_ylabel("Meilleur cout")
    ax.set_xlim(0, 100)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_file, dpi=220)
    plt.close(fig)


def draw_table(rows, output_file):
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.axis("off")
    columns = ["Methode", "Cout", "Temps", "Gap exact", "Iterations", "Tournees"]
    data = []
    for row in rows:
        data.append(
            [
                row["key"],
                format_number(row["cost"]),
                f"{row['time_seconds']:.2f}s",
                f"{format_number(row['gap_exact_percent'])}%",
                row["iterations"],
                " / ".join(format_number(value) for value in row["route_costs"]),
            ]
        )
    table = ax.table(cellText=data, colLabels=columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 1.8)
    for (row_index, col_index), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if row_index == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", weight="bold")
        elif row_index % 2 == 0:
            cell.set_facecolor("#f8fafc")
    ax.set_title("Tableau comparatif des metaheuristiques", fontsize=14, fontweight="bold", pad=16)
    fig.tight_layout()
    fig.savefig(output_file, dpi=220, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def draw_dashboard(rows, output_file):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Dashboard metaheuristiques - mTSP", fontsize=18, fontweight="bold")

    best = min(row["cost"] for row in rows)
    axes[0, 0].bar(
        [row["key"] for row in rows],
        [row["cost"] for row in rows],
        color=["#16a34a" if row["cost"] == best else "#2563eb" for row in rows],
    )
    axes[0, 0].set_title("Cout total", fontweight="bold")
    axes[0, 0].set_ylabel("Distance")
    axes[0, 0].grid(axis="y", alpha=0.25)

    axes[0, 1].bar([row["key"] for row in rows], [row["time_seconds"] for row in rows], color="#f59e0b")
    axes[0, 1].set_title("Temps d'execution", fontweight="bold")
    axes[0, 1].set_ylabel("Secondes")
    axes[0, 1].grid(axis="y", alpha=0.25)

    colors = {"GA": "#2563eb", "SA": "#dc2626", "Tabou": "#7c3aed"}
    for row in rows:
        x_values = normalized_progress(row)
        y_values = [item[row["history_best"]] for item in row["history"]]
        x_values, y_values = sample_series(x_values, y_values)
        axes[1, 0].plot(x_values, y_values, label=row["key"], linewidth=2.2, color=colors.get(row["key"], "#0891b2"))
    axes[1, 0].set_title("Convergence", fontweight="bold")
    axes[1, 0].set_xlabel("Progression (%)")
    axes[1, 0].set_ylabel("Meilleur cout")
    axes[1, 0].set_xlim(0, 100)
    axes[1, 0].grid(True, alpha=0.25)
    axes[1, 0].legend()

    axes[1, 1].axis("off")
    summary = [
        [row["key"], format_number(row["cost"]), f"{row['time_seconds']:.2f}s", f"{format_number(row['gap_exact_percent'])}%"]
        for row in rows
    ]
    table = axes[1, 1].table(
        cellText=summary,
        colLabels=["Methode", "Cout", "Temps", "Gap exact"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)
    axes[1, 1].set_title("Resume", fontweight="bold")
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig.savefig(output_file, dpi=220)
    plt.close(fig)


def draw_all_charts(rows):
    draw_cost_chart(rows, COSTS_FILE)
    draw_time_chart(rows, TIMES_FILE)
    draw_convergence_overlay(rows, CONVERGENCE_FILE)
    draw_table(rows, TABLE_FILE)
    draw_dashboard(rows, DASHBOARD_FILE)


def compare_metaheuristics(num_students):
    rows = []
    for algorithm in ALGORITHMS:
        print(f"Execution {algorithm['name']}...")
        try:
            rows.append(run_algorithm(algorithm, num_students))
        except Exception as error:
            rows.append(
                {
                    "key": algorithm["key"],
                    "name": algorithm["name"],
                    "status": "ERREUR",
                    "cost": None,
                    "time_seconds": 0.0,
                    "iterations": 0,
                    "route_costs": [],
                    "routes": [],
                    "history": [],
                    "history_x": algorithm["history_x"],
                    "history_best": algorithm["history_best"],
                    "result_file": str(algorithm["result_file"]),
                    "solution_file": str(algorithm["solution_file"]),
                    "error": str(error),
                }
            )

    ok_rows = [row for row in rows if row["status"] == "OK"]
    if not ok_rows:
        raise RuntimeError("Aucune metaheuristique n'a produit un resultat valide.")

    exact_reference = read_best_exact_cost()
    best_meta = compute_gaps(rows, exact_reference)
    tree_paths = generate_all_step_trees()
    write_csv(rows)
    write_text_report(rows, num_students, best_meta, exact_reference, tree_paths)
    draw_all_charts(ok_rows)
    return rows, tree_paths, best_meta, exact_reference


def main():
    parser = argparse.ArgumentParser(
        description="Compare les metaheuristiques du projet mTSP et genere les graphes pedagogiques."
    )
    parser.add_argument("--students", "-m", type=int, default=3, help="Nombre d'etudiants.")
    args = parser.parse_args()

    rows, tree_paths, best_meta, exact_reference = compare_metaheuristics(args.students)
    print("\nComparaison metaheuristique terminee.")
    for row in rows:
        print(
            f"- {row['key']}: statut={row['status']}, "
            f"cout={format_number(row['cost'])}, temps={row['time_seconds']:.2f}s"
        )
        if row["error"]:
            print(f"  Erreur: {row['error']}")
    print(f"Meilleur meta : {format_number(best_meta)}")
    print(f"Reference exacte : {format_number(exact_reference)}")
    print(f"CSV       : {CSV_FILE}")
    print(f"Rapport   : {TEXT_FILE}")
    print(f"Dashboard : {DASHBOARD_FILE}")
    print("Arbres    :")
    for key, path in tree_paths.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
