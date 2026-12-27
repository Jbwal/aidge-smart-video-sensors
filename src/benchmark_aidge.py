import argparse import time

from src.monitoring.benchmark import AidgeBenchmark from src.monitoring.report import BenchmarkReport

def fake_inference(): """ Simulation temporaire d'une inférence. À remplacer par l'exécution réelle du modèle. """ time.sleep(0.01)

def main():

parser = argparse.ArgumentParser(
    description="Benchmark des architectures Aidge"
)

parser.add_argument(
    "--warmup",
    type=int,
    default=10
)

parser.add_argument(
    "--iterations",
    type=int,
    default=100
)

parser.add_argument(
    "--results",
    type=str,
    default="results"
)

args = parser.parse_args()

architectures = [
    "v2",
    "bikelite64x4",
    "bikelite96x4",
    "bikelite64x6"
]

benchmark = AidgeBenchmark(
    results_dir=args.results
)

print("\n===== AIDGE BENCHMARK =====")

# Enregistrement des architectures
for arch in architectures:

    benchmark.add_architecture(arch)

# Mesures temporelles
for arch in architectures:

    print(f"\nBenchmark : {arch}")

    benchmark.measure(
        arch,
        fake_inference,
        warmup=args.warmup,
        iterations=args.iterations
    )

# Affichage
benchmark.show_results()

# Export CSV
benchmark.export_csv()

# Génération des graphiques
report = BenchmarkReport(
    benchmark.results,
    output_dir=f"{args.results}/png"
)

report.generate_all()

print("\n===== BENCHMARK TERMINÉ =====")


if name == "main": main()
