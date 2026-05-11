import argparse
import os
import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
EXACT_DIR = PROJECT_DIR / "exact_methode"
META_DIR = PROJECT_DIR / "metaheuristics"


SINGLE_ALGORITHMS = {
    "plne": ("PLNE", EXACT_DIR / "PLNE.py"),
    "dp": ("Programmation dynamique", EXACT_DIR / "prog_dynamic.py"),
    "bb": ("Branch and Bound", EXACT_DIR / "B&B.py"),
    "ga": ("Algorithme genetique", META_DIR / "Algo_genetic.py"),
    "sa": ("Recuit simule", META_DIR / "Recuit_simule.py"),
    "tabou": ("Recherche tabou", META_DIR / "tabou.py"),
}


def run_python(script, args=None, input_text=None, timeout=None):
    args = args or []
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    return subprocess.run(
        [sys.executable, str(script), *args],
        input=input_text,
        text=True,
        cwd=str(script.parent),
        env=env,
        timeout=timeout,
    )


def run_single(key, students, timeout):
    label, script = SINGLE_ALGORITHMS[key]
    print(f"\n===== {label} =====", flush=True)
    run_python(script, input_text=f"{students}\n", timeout=timeout)


def run_exact(students, timeout):
    for key in ("plne", "dp", "bb"):
        run_single(key, students, timeout)


def run_meta(students, timeout):
    for key in ("ga", "sa", "tabou"):
        run_single(key, students, timeout)


def run_compare(students, timeout):
    print("\n===== Comparaison methodes exactes =====", flush=True)
    run_python(
        EXACT_DIR / "comparer_exactes.py",
        args=["--students", str(students), "--timeout", str(timeout)],
        timeout=max(timeout * 3, timeout + 60),
    )
    print("\n===== Comparaison metaheuristiques =====", flush=True)
    run_python(
        META_DIR / "comparer_metaheuristiques.py",
        args=["--students", str(students)],
        timeout=max(timeout * 2, timeout + 60),
    )


def run_trees(timeout):
    print("\n===== Arbres d'etapes exactes =====", flush=True)
    run_python(EXACT_DIR / "arbres_etapes_exactes.py", timeout=timeout)
    print("\n===== Arbres d'etapes metaheuristiques =====", flush=True)
    run_python(META_DIR / "arbres_etapes_metaheuristiques.py", timeout=timeout)


def run_validation(students, timeout):
    run_compare(students, timeout)
    print("\n===== Validation finale =====", flush=True)
    run_python(PROJECT_DIR / "validation_finale.py", timeout=timeout)


def ask_menu_choice():
    print("\nProjet mTSP - menu de test")
    print("1. Lancer les methodes exactes")
    print("2. Lancer les metaheuristiques")
    print("3. Comparer exactes + metaheuristiques")
    print("4. Generer seulement les arbres d'etapes")
    print("5. Lancer un algorithme precis")
    print("6. Validation finale complete")
    choice = input("Votre choix : ").strip()
    return choice


def ask_students(default_students):
    raw_value = input(f"Nombre d'etudiants [{default_students}] : ").strip()
    if not raw_value:
        return default_students
    return int(raw_value)


def ask_single_key():
    print("Algorithmes disponibles :")
    for key, (label, _) in SINGLE_ALGORITHMS.items():
        print(f"- {key}: {label}")
    key = input("Algorithme : ").strip().lower()
    if key not in SINGLE_ALGORITHMS:
        raise ValueError(f"Algorithme inconnu : {key}")
    return key


def run_menu(default_students, timeout):
    choice = ask_menu_choice()
    if choice in {"1", "2", "3", "5", "6"}:
        students = ask_students(default_students)
    else:
        students = default_students

    if choice == "1":
        run_exact(students, timeout)
    elif choice == "2":
        run_meta(students, timeout)
    elif choice == "3":
        run_compare(students, timeout)
    elif choice == "4":
        run_trees(timeout)
    elif choice == "5":
        run_single(ask_single_key(), students, timeout)
    elif choice == "6":
        run_validation(students, timeout)
    else:
        raise ValueError("Choix invalide.")


def main():
    parser = argparse.ArgumentParser(
        description="Point d'entree pour tester et visualiser le projet mTSP."
    )
    parser.add_argument(
        "action",
        nargs="?",
        default="menu",
        choices=[
            "menu",
            "exact",
            "meta",
            "compare",
            "trees",
            "validate",
            "all",
            "plne",
            "dp",
            "bb",
            "ga",
            "sa",
            "tabou",
        ],
        help="Action a executer.",
    )
    parser.add_argument("--students", "-m", type=int, default=3, help="Nombre d'etudiants.")
    parser.add_argument("--timeout", type=int, default=240, help="Temps maximum par script, en secondes.")
    args = parser.parse_args()

    if args.action == "menu":
        run_menu(args.students, args.timeout)
    elif args.action == "exact":
        run_exact(args.students, args.timeout)
    elif args.action == "meta":
        run_meta(args.students, args.timeout)
    elif args.action == "compare":
        run_compare(args.students, args.timeout)
    elif args.action == "trees":
        run_trees(args.timeout)
    elif args.action == "validate":
        run_validation(args.students, args.timeout)
    elif args.action == "all":
        run_exact(args.students, args.timeout)
        run_meta(args.students, args.timeout)
        run_compare(args.students, args.timeout)
        run_trees(args.timeout)
        run_python(PROJECT_DIR / "validation_finale.py", timeout=args.timeout)
    else:
        run_single(args.action, args.students, args.timeout)

    print("\nTermine. Les fichiers sont dans le dossier results/.")


if __name__ == "__main__":
    main()
