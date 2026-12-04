import argparse
from .core import run_pipeline


def main():
    p = argparse.ArgumentParser(description="ROMAN-ROBUST benchmark")
    p.add_argument("--data", default="data/sample/sample.csv")
    p.add_argument("--output", default="results/report.json")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--study", metavar="OUT_DIR", help="run the v0.2 study (5 seeds, 2 models, spelling variants, normaliser) into OUT_DIR")
    p.add_argument("--bootstrap", type=int, default=500, help="bootstrap resamples for the study")
    a = p.parse_args()
    if a.study:
        from .study import run_study
        run_study(a.data, a.study, n_boot=a.bootstrap)
        return
    report = run_pipeline(a.data, a.output, a.seed)
    print(f"records={report['dataset_audit']['records']} clean_macro_f1={report['experiment']['clean']['macro_f1']:.4f} report={a.output}")


if __name__ == "__main__":
    main()
