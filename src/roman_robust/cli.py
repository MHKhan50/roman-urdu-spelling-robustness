import argparse, csv
from pathlib import Path
from .core import run_pipeline

def main():
 p=argparse.ArgumentParser(description='ROMAN-ROBUST benchmark'); p.add_argument('--data',default='data/sample/sample.csv'); p.add_argument('--output',default='results/report.json'); p.add_argument('--seed',type=int,default=17); a=p.parse_args()
 report=run_pipeline(a.data,a.output,a.seed); print(f"records={report['dataset_audit']['records']} clean_macro_f1={report['experiment']['clean']['macro_f1']:.4f} report={a.output}")
if __name__=='__main__': main()
