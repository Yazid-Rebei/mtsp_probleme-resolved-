import argparse
import csv
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arbres_etapes_exactes import generate_all_step_trees


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results" / "comparaisons" / "exactes"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILE = RESULTS_DIR / "exactes_comparaison.csv"
TEXT_FILE = RESULTS_DIR / "exactes_comparaison.txt"
DASHBOARD_FILE = RESULTS_DIR / "exactes_dashboard.png"
COSTS_FILE = RESULTS_DIR / "exactes_couts.png"
TIMES_FILE = RESULTS_DIR / "exactes_temps.png"
PERFORMANCE_FILE = RESULTS_DIR / "exactes_performance.png"
TABLE_FILE = RESULTS_DIR / "exactes_tableau.png"


ALGORITHMS = [
    {
        "key": "PLNE",
        "name": "PLNE",
        "script": PROJECT_DIR / "exact_methode" / "PLNE.py",
        "result_file": PROJECT_DIR / "results" / "PL" / "PLNE_result.txt",
        "extra_file": PROJECT_DIR / "results" / "PL" / "PLNE_solver.log",
    },
    {
        "key": "DP",
        "name": "Programmation dynamique",
        "script": PROJECT_DIR / "exact_methode" / "prog_dynamic.py",
        "result_file": PROJECT_DIR / "results" / "DP" / "DP_result.txt",
    },
    {
        "key": "BB",
        "name": "Branch and Bound",
        "script": PROJECT_DIR / "exact_methode" / "B&B.py",
        "result_file": PROJECT_DIR / "results" / "BB" / "BB_result.txt",
    },
]


def parse_float(text, patterns):
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None
    return None


def parse_int(text, patterns):
    value = parse_float(text, patterns)
    if value is None:
        return None
    return int(value)


def read_text_if_exists(path):
    path = Path(path)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


def count_routes_in_result(text):
    if "TOURNEES TROUVEES" in text:
        route_section = text.split("TOURNEES TROUVEES", 1)[1]
        if "FICHIERS GENERES" in route_section:
            route_section = route_section.split("FICHIERS GENERES", 1)[0]
    else:
        route_section = text
    return len(re.findall(r"^Etudiant\s+\d+\s*:", route_section, flags=re.MULTILINE))


def parse_result_text(text, algorithm):
    cost = parse_float(
        text,
        [
            r"Cout total optimal\s*[:=]\s*([-+]?\d+(?:\.\d+)?)",
            r"Meilleur cout\s*[:=]\s*([-+]?\d+(?:\.\d+)?)",
            r"Cout\s+total\s+optimal\s*=\s*([-+]?\d+(?:\.\d+)?)",
        ],
    )
    routes = count_routes_in_result(text)
    metric_label = "Indicateur"
    metric_value = None

    if algorithm["key"] == "DP":
        metric_label = "Etapes DP"
        metric_value = parse_int(text, [r"Etapes DP enregistrees\s*:\s*(\d+)"])
    elif algorithm["key"] == "BB":
        metric_label = "Noeuds B&B"
        metric_value = parse_int(text, [r"Noeuds explores\s*:\s*(\d+)"])
    elif algorithm["key"] == "PLNE":
        metric_label = "Iterations CBC"
        solver_text = read_text_if_exists(algorithm.get("extra_file", ""))
        metric_value = parse_int(solver_text, [r"Total iterations:\s*(\d+)"])
        nodes = parse_int(solver_text, [r"Enumerated nodes:\s*(\d+)"])
        if nodes is not None:
            metric_label = "Noeuds CBC"
            metric_value = nodes

    return {
        "cost": cost,
        "routes": routes,
        "metric_label": metric_label,
        "metric_value": metric_value,
    }


def run_algorithm(algorithm, num_students, timeout):
    started_wall = time.time()
    started = time.perf_counter()
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

    process = subprocess.run(
        [sys.executable, str(algorithm["script"])],
        input=f"{num_students}\n",
        text=True,
        cwd=str(algorithm["script"].parent),
        env=env,
        capture_output=True,
        timeout=timeout,
    )
    elapsed = time.perf_counter() - started

    result_text = ""
    result_file = algorithm["result_file"]
    if result_file.exists() and result_file.stat().st_mtime >= started_wall - 1.0:
        result_text = read_text_if_exists(result_file)

    if not result_text:
        result_text = process.stdout + "\n" + process.stderr

    parsed = parse_result_text(result_text, algorithm)
    status = "OK" if process.returncode == 0 and parsed["cost"] is not None else "ERREUR"
    error_excerpt = ""
    if status != "OK":
        error_excerpt = (process.stderr or process.stdout).strip().splitlines()[-4:]
        error_excerpt = " | ".join(error_excerpt)

    return {
        "key": algorithm["key"],
        "name": algorithm["name"],
        "status": status,
        "cost": parsed["cost"],
        "time_seconds": elapsed,
        "routes": parsed["routes"],
        "metric_label": parsed["metric_label"],
        "metric_value": parsed["metric_value"],
        "result_file": str(result_file),
        "error": error_excerpt,
    }


def compute_gaps(rows):
    valid_costs = [row["cost"] for row in rows if row["status"] == "OK" and row["cost"] is not None]
    best_cost = min(valid_costs) if valid_costs else None
    for row in rows:
        if best_cost and row["cost"] is not None:
            row["gap_percent"] = 100.0 * (row["cost"] - best_cost) / best_cost
        else:
            row["gap_percent"] = None
    return best_cost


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
        "gap_pourcent",
        "routes",
        "indicateur",
        "valeur_indicateur",
        "fichier_resultat",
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
                    "gap_pourcent": format_number(row["gap_percent"], decimals=4),
                    "routes": row["routes"],
                    "indicateur": row["metric_label"],
                    "valeur_indicateur": format_number(row["metric_value"]),
                    "fichier_resultat": row["result_file"],
                    "erreur": row["error"],
                }
            )


def write_text_report(rows, best_cost, num_students, tree_paths):
    lines = [
        "=========================================================",
        "COMPARAISON DES METHODES EXACTES - mTSP",
        "=========================================================",
        f"Nombre d'etudiants : {num_students}",
        f"Meilleur cout observe : {format_number(best_cost)}",
        "",
        "METHODES",
        "---------------------------------------------------------",
    ]
    for row in rows:
        lines.append(
            f"{row['name']:<28} | statut={row['status']:<6} | "
            f"cout={format_number(row['cost']):>8} | "
            f"temps={row['time_seconds']:.3f}s | "
            f"gap={format_number(row['gap_percent'])}% | "
            f"{row['metric_label']}={format_number(row['metric_value'])}"
        )
        if row["error"]:
            lines.append(f"  Erreur : {row['error']}")

    lines.extend(
        [
            "",
            "IMAGES DE COMPARAISON",
            "---------------------------------------------------------",
            f"Dashboard       : {DASHBOARD_FILE}",
            f"Couts           : {COSTS_FILE}",
            f"Temps           : {TIMES_FILE}",
            f"Performance     : {PERFORMANCE_FILE}",
            f"Tableau         : {TABLE_FILE}",
            "",
            "ARBRES D'ETAPES",
            "---------------------------------------------------------",
        ]
    )
    for key, path in tree_paths.items():
        lines.append(f"{key:<5}: {path}")

    TEXT_FILE.write_text("\n".join(lines), encoding="utf-8")


def valid_rows(rows):
    return [row for row in rows if row["status"] == "OK" and row["cost"] is not None]


def draw_cost_chart(rows, output_file):
    rows = valid_rows(rows)
    fig, ax = plt.subplots(figsize=(10, 6))
    if not rows:
        ax.text(0.5, 0.5, "Aucun resultat valide", ha="center", va="center")
        ax.axis("off")
    else:
        best = min(row["cost"] for row in rows)
        colors = ["#16a34a" if row["cost"] == best else "#2563eb" for row in rows]
        bars = ax.bar([row["key"] for row in rows], [row["cost"] for row in rows], color=colors)
        ax.bar_label(bars, labels=[format_number(row["cost"]) for row in rows], padding=4, fontweight="bold")
        ax.set_ylabel("Distance totale")
        ax.set_title("Comparaison des couts - methodes exactes", fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_file, dpi=220)
    plt.close(fig)


def draw_time_chart(rows, output_file):
    rows = valid_rows(rows)
    fig, ax = plt.subplots(figsize=(10, 6))
    if not rows:
        ax.text(0.5, 0.5, "Aucun resultat valide", ha="center", va="center")
        ax.axis("off")
    else:
        bars = ax.bar([row["key"] for row in rows], [row["time_seconds"] for row in rows], color="#f59e0b")
        ax.bar_label(bars, labels=[f"{row['time_seconds']:.2f}s" for row in rows], padding=4, fontweight="bold")
        ax.set_ylabel("Temps d'execution (s)")
        ax.set_title("Comparaison des temps - methodes exactes", fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_file, dpi=220)
    plt.close(fig)


def draw_performance_chart(rows, output_file):
    rows = valid_rows(rows)
    fig, ax = plt.subplots(figsize=(10, 6))
    if not rows:
        ax.text(0.5, 0.5, "Aucun resultat valide", ha="center", va="center")
        ax.axis("off")
    else:
        costs = [row["cost"] for row in rows]
        times = [row["time_seconds"] for row in rows]
        ax.scatter(times, costs, s=260, color="#0891b2", edgecolors="#0f172a", linewidths=1.5)
        for row in rows:
            ax.annotate(
                row["key"],
                (row["time_seconds"], row["cost"]),
                textcoords="offset points",
                xytext=(8, 8),
                fontsize=10,
                fontweight="bold",
            )
        ax.set_xlabel("Temps (s)")
        ax.set_ylabel("Distance totale")
        ax.set_title("Performance : plus bas et plus a gauche est meilleur", fontweight="bold")
        ax.set_xlim(left=0)
        if len(set(costs)) == 1:
            ax.set_ylim(min(costs) * 0.98, max(costs) * 1.02)
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_file, dpi=220)
    plt.close(fig)


def draw_table(rows, output_file):
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.axis("off")
    columns = ["Methode", "Statut", "Cout", "Temps", "Gap", "Indicateur"]
    data = []
    for row in rows:
        data.append(
            [
                row["key"],
                row["status"],
                format_number(row["cost"]),
                f"{row['time_seconds']:.2f}s",
                f"{format_number(row['gap_percent'])}%",
                f"{row['metric_label']}: {format_number(row['metric_value'])}",
            ]
        )
    table = ax.table(cellText=data, colLabels=columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    for (row_index, col_index), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if row_index == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", weight="bold")
        elif row_index % 2 == 0:
            cell.set_facecolor("#f8fafc")
    ax.set_title("Tableau comparatif des methodes exactes", fontsize=14, fontweight="bold", pad=16)
    fig.tight_layout()
    fig.savefig(output_file, dpi=220, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def draw_dashboard(rows, output_file):
    rows_ok = valid_rows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Dashboard methodes exactes - mTSP", fontsize=18, fontweight="bold")

    if rows_ok:
        best = min(row["cost"] for row in rows_ok)
        axes[0, 0].bar(
            [row["key"] for row in rows_ok],
            [row["cost"] for row in rows_ok],
            color=["#16a34a" if row["cost"] == best else "#2563eb" for row in rows_ok],
        )
        axes[0, 0].set_title("Cout total", fontweight="bold")
        axes[0, 0].set_ylabel("Distance")
        axes[0, 0].grid(axis="y", alpha=0.25)

        axes[0, 1].bar(
            [row["key"] for row in rows_ok],
            [row["time_seconds"] for row in rows_ok],
            color="#f59e0b",
        )
        axes[0, 1].set_title("Temps d'execution", fontweight="bold")
        axes[0, 1].set_ylabel("Secondes")
        axes[0, 1].grid(axis="y", alpha=0.25)

        axes[1, 0].scatter(
            [row["time_seconds"] for row in rows_ok],
            [row["cost"] for row in rows_ok],
            s=220,
            color="#0891b2",
            edgecolors="#0f172a",
        )
        for row in rows_ok:
            axes[1, 0].annotate(row["key"], (row["time_seconds"], row["cost"]), xytext=(8, 8), textcoords="offset points")
        axes[1, 0].set_title("Temps vs cout", fontweight="bold")
        axes[1, 0].set_xlabel("Secondes")
        axes[1, 0].set_ylabel("Distance")
        axes[1, 0].grid(True, alpha=0.25)
    else:
        for axis in axes.flat[:3]:
            axis.text(0.5, 0.5, "Aucun resultat valide", ha="center", va="center")
            axis.axis("off")

    axes[1, 1].axis("off")
    summary = []
    for row in rows:
        summary.append(
            [
                row["key"],
                format_number(row["cost"]),
                f"{row['time_seconds']:.2f}s",
                f"{format_number(row['gap_percent'])}%",
            ]
        )
    table = axes[1, 1].table(
        cellText=summary,
        colLabels=["Methode", "Cout", "Temps", "Gap"],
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
    draw_performance_chart(rows, PERFORMANCE_FILE)
    draw_table(rows, TABLE_FILE)
    draw_dashboard(rows, DASHBOARD_FILE)


def compare_exact_methods(num_students, timeout):
    rows = []
    for algorithm in ALGORITHMS:
        print(f"Execution {algorithm['name']}...")
        try:
            row = run_algorithm(algorithm, num_students, timeout)
        except subprocess.TimeoutExpired:
            row = {
                "key": algorithm["key"],
                "name": algorithm["name"],
                "status": "TIMEOUT",
                "cost": None,
                "time_seconds": float(timeout),
                "routes": 0,
                "metric_label": "Timeout",
                "metric_value": None,
                "result_file": str(algorithm["result_file"]),
                "error": f"Temps limite depasse ({timeout}s)",
                "gap_percent": None,
            }
        rows.append(row)

    best_cost = compute_gaps(rows)
    tree_paths = generate_all_step_trees()
    write_csv(rows)
    write_text_report(rows, best_cost, num_students, tree_paths)
    draw_all_charts(rows)
    return rows, tree_paths


def main():
    parser = argparse.ArgumentParser(
        description="Compare les methodes exactes du projet mTSP et genere les graphes pedagogiques."
    )
    parser.add_argument("--students", "-m", type=int, default=3, help="Nombre d'etudiants.")
    parser.add_argument("--timeout", type=int, default=240, help="Temps maximum par methode, en secondes.")
    args = parser.parse_args()

    rows, tree_paths = compare_exact_methods(args.students, args.timeout)
    print("\nComparaison exacte terminee.")
    for row in rows:
        print(
            f"- {row['key']}: statut={row['status']}, "
            f"cout={format_number(row['cost'])}, temps={row['time_seconds']:.2f}s"
        )
    print(f"CSV       : {CSV_FILE}")
    print(f"Rapport   : {TEXT_FILE}")
    print(f"Dashboard : {DASHBOARD_FILE}")
    print("Arbres    :")
    for key, path in tree_paths.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
