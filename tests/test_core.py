import csv
from pathlib import Path
from roman_robust.core import load_csv, metrics, perturb, CharNgramNB, split_rows, run_pipeline

def test_load_and_alias(tmp_path):
 p=tmp_path/'x.csv'; p.write_text('text,label\nacha,pos\nbura,neg\ntheek,neu\n',encoding='utf8')
 assert [y for _,y in load_csv(p)]==['positive','negative','neutral']
def test_metrics_perfect():
 m=metrics(['a','b'],['a','b']); assert m['accuracy']==1 and m['macro_f1']==1
def test_perturbations():
 assert perturb('bohaaat acha','repeat')=='bohaat acha'
 assert perturb('hello world','case')=='HELLO WORLD'
 assert perturb('hello world','spacing')=='hello  world'
def test_split_reproducible():
 rows=[(str(i), 'a' if i%2 else 'b') for i in range(20)]
 assert split_rows(rows,seed=3)==split_rows(rows,seed=3)
def test_model_learns_simple_pattern():
 rows=[('acha bohat','positive')]*8+[('bura bakwas','negative')]*8
 tr,te=split_rows(rows,seed=1); model=CharNgramNB().fit(tr)
 assert model.predict(['acha bohat','bura bakwas'])==['positive','negative']
def test_pipeline_writes_report(tmp_path):
 p=Path(__file__).parents[1]/'data/sample/sample.csv'; out=tmp_path/'report.json'
 r=run_pipeline(p,out); assert out.exists() and r['quality_audit']['passed']
