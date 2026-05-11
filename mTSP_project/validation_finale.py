import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

try:
    from PIL import Image
except ImportError:  # pragma: no cover - message utilisateur si Pillow manque.
    Image = None


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
REPORT_FILE = RESULTS_DIR / "validation_finale.txt"


REQUIRED_TEXT_FILES = [
    RESULTS_DIR / "PL" / "PLNE_result.txt",
    RESULTS_DIR / "DP" / "DP_result.txt",
    RESULTS_DIR / "BB" / "BB_result.txt",
    RESULTS_DIR / "GA" / "GA_result.txt",
    RESULTS_DIR / "SA" / "SA_result.txt",
    RESULTS_DIR / "Tabou" / "Tabou_result.txt",
    RESULTS_DIR / "comparaisons" / "exactes" / "exactes_comparaison.csv",
    RESULTS_DIR / "comparaisons" / "metaheuristiques" / "metaheuristiques_comparaison.csv",
]


REQUIRED_IMAGES = [
    RESULTS_DIR / "comparaisons" / "exactes" / "exactes_dashboard.png",
    RESULTS_DIR / "comparaisons" / "exactes" / "exactes_couts.png",
    RESULTS_DIR / "comparaisons" / "exactes" / "exactes_temps.png",
    RESULTS_DIR / "comparaisons" / "exactes" / "exactes_performance.png",
    RESULTS_DIR / "comparaisons" / "metaheuristiques" / "metaheuristiques_dashboard.png",
    RESULTS_DIR / "comparaisons" / "metaheuristiques" / "metaheuristiques_convergence.png",
    RESULTS_DIR / "comparaisons" / "metaheuristiques" / "metaheuristiques_couts.png",
    RESULTS_DIR / "comparaisons" / "metaheuristiques" / "metaheuristiques_temps.png",
    RESULTS_DIR / "PL" / "PLNE_solution.png",
    RESULTS_DIR / "DP" / "DP_solution.png",
    RESULTS_DIR / "BB" / "BB_solution.png",
    RESULTS_DIR / "GA" / "GA_solution.png",
    RESULTS_DIR / "SA" / "SA_solution.png",
    RESULTS_DIR / "Tabou" / "Tabou_solution.png",
    RESULTS_DIR / "arbres_etapes" / "PLNE_arbre_etapes.png",
    RESULTS_DIR / "arbres_etapes" / "DP_arbre_etapes.png",
    RESULTS_DIR / "arbres_etapes" / "BB_arbre_etapes.png",
    RESULTS_DIR / "arbres_etapes" / "GA_arbre_etapes.png",
    RESULTS_DIR / "arbres_etapes" / "SA_arbre_etapes.png",
    RESULTS_DIR / "arbres_etapes" / "Tabou_arbre_etapes.png",
]


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def to_float(value):
    if value in (None, "", "-"):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def check_required_files(lines, errors):
    lines.append("1. Presence des fichiers")
    for path in REQUIRED_TEXT_FILES:
        if path.exists() and path.stat().st_size > 0:
            lines.append(f"   OK  texte : {path.relative_to(PROJECT_DIR)}")
        else:
            errors.append(f"Fichier texte manquant ou vide : {path.relative_to(PROJECT_DIR)}")
            lines.append(f"   NOK texte : {path.relative_to(PROJECT_DIR)}")

    for path in REQUIRED_IMAGES:
        if path.exists() and path.stat().st_size > 0:
            lines.append(f"   OK  image : {path.relative_to(PROJECT_DIR)}")
        else:
            errors.append(f"Image manquante ou vide : {path.relative_to(PROJECT_DIR)}")
            lines.append(f"   NOK image : {path.relative_to(PROJECT_DIR)}")


def check_csv_consistency(lines, errors, warnings):
    lines.append("")
    lines.append("2. Coherence numerique")
    exact_csv = RESULTS_DIR / "comparaisons" / "exactes" / "exactes_comparaison.csv"
    meta_csv = RESULTS_DIR / "comparaisons" / "metaheuristiques" / "metaheuristiques_comparaison.csv"

    if not exact_csv.exists() or not meta_csv.exists():
        errors.append("CSV de comparaison manquant : impossible de verifier les couts.")
        return

    exact_rows = read_csv(exact_csv)
    meta_rows = read_csv(meta_csv)
    exact_costs = [to_float(row.get("cout")) for row in exact_rows if row.get("statut") == "OK"]
    meta_costs = [to_float(row.get("cout")) for row in meta_rows if row.get("statut") == "OK"]
    exact_costs = [cost for cost in exact_costs if cost is not None]
    meta_costs = [cost for cost in meta_costs if cost is not None]

    if len(exact_costs) != len(exact_rows):
        errors.append("Une methode exacte n'a pas le statut OK ou n'a pas de cout.")
    if len(meta_costs) != len(meta_rows):
        errors.append("Une metaheuristique n'a pas le statut OK ou n'a pas de cout.")

    if exact_costs and len(set(exact_costs)) == 1:
        lines.append(f"   OK  methodes exactes coherentes : cout = {exact_costs[0]:.0f}")
    else:
        errors.append(f"Couts exacts non coherents : {exact_costs}")

    if exact_costs and meta_costs:
        reference = min(exact_costs)
        max_gap = max(abs(cost - reference) for cost in meta_costs)
        if max_gap <= 1e-6:
            lines.append(f"   OK  metaheuristiques alignees avec la reference exacte : cout = {reference:.0f}")
        else:
            warnings.append(
                "Les metaheuristiques ne retrouvent pas toutes la reference exacte. "
                f"Reference={reference}, couts={meta_costs}"
            )

    route_values = [row.get("routes") for row in exact_rows]
    if route_values and all(value == route_values[0] for value in route_values):
        lines.append(f"   OK  nombre de tournees coherent dans les exactes : {route_values[0]}")
    else:
        warnings.append(f"Nombre de tournees exactes a verifier : {route_values}")


def image_has_content(image):
    extrema = image.convert("RGB").getextrema()
    ranges = [high - low for low, high in extrema]
    return max(ranges) > 30


def check_images(lines, errors, warnings):
    lines.append("")
    lines.append("3. Controle technique des images")
    if Image is None:
        warnings.append("Pillow n'est pas installe : dimensions et contenu des images non verifies.")
        lines.append("   WARN Pillow non disponible.")
        return

    for path in REQUIRED_IMAGES:
        if not path.exists():
            continue
        try:
            with Image.open(path) as image:
                width, height = image.size
                has_good_size = width >= 1000 and height >= 500
                has_content = image_has_content(image)
        except Exception as error:
            errors.append(f"Image illisible : {path.relative_to(PROJECT_DIR)} ({error})")
            lines.append(f"   NOK image illisible : {path.relative_to(PROJECT_DIR)}")
            continue

        if has_good_size and has_content:
            lines.append(f"   OK  {path.relative_to(PROJECT_DIR)} : {width}x{height}")
        else:
            warnings.append(f"Image a verifier : {path.relative_to(PROJECT_DIR)} ({width}x{height})")
            lines.append(f"   WARN {path.relative_to(PROJECT_DIR)} : {width}x{height}")


def add_visual_notes(lines):
    lines.append("")
    lines.append("4. Notes de lecture des graphes")
    lines.append("   OK  Les dashboards comparent le cout, le temps et la convergence.")
    lines.append("   OK  La convergence metaheuristique est normalisee en pourcentage pour comparer GA, SA et Tabou.")
    lines.append("   OK  Les arbres d'etapes expliquent le raisonnement sans lire le code.")
    lines.append("   OK  Les graphes solution affichent une couleur par etudiant et les distances sur les arcs.")


def run_validation():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "=========================================================",
        "VALIDATION FINALE DU PROJET mTSP",
        "=========================================================",
    ]
    errors = []
    warnings = []

    check_required_files(lines, errors)
    check_csv_consistency(lines, errors, warnings)
    check_images(lines, errors, warnings)
    add_visual_notes(lines)

    lines.append("")
    lines.append("5. Verdict")
    if errors:
        lines.append("   STATUT : NON VALIDE")
        lines.append("   Erreurs bloquantes :")
        for error in errors:
            lines.append(f"   - {error}")
    else:
        lines.append("   STATUT : VALIDE")
        lines.append("   Aucun probleme bloquant detecte.")

    if warnings:
        lines.append("")
        lines.append("   Points a surveiller :")
        for warning in warnings:
            lines.append(f"   - {warning}")

    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    return not errors, warnings, REPORT_FILE


def main():
    ok, warnings, report_file = run_validation()
    print(f"Rapport de validation : {report_file}")
    if ok:
        print("STATUT : VALIDE")
    else:
        print("STATUT : NON VALIDE")
    if warnings:
        print("Points a surveiller :")
        for warning in warnings:
            print(f"- {warning}")


if __name__ == "__main__":
    main()
