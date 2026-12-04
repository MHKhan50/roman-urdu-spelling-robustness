"""Lightweight, dependency-free Roman Urdu robustness benchmark."""
from __future__ import annotations
import csv, json, math, random, re
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("negative", "neutral", "positive")
TOKEN_RE = re.compile(r"[a-z0-9']+", re.I)

def load_csv(path: str | Path):
    rows=[]
    with open(path, encoding='utf-8-sig', newline='') as f:
        reader=csv.DictReader(f)
        fields={x.lower().strip():x for x in (reader.fieldnames or [])}
        text_col=next((fields[x] for x in ('comment','review','text','sentence') if x in fields), None)
        label_col=next((fields[x] for x in ('sentiment','label','class') if x in fields), None)
        if not text_col or not label_col: raise ValueError('CSV must contain text/comment/review and sentiment/label columns')
        for row in reader:
            text=(row.get(text_col) or '').strip(); label=(row.get(label_col) or '').strip().lower()
            aliases={'pos':'positive','neg':'negative','neu':'neutral','neative':'negative'}  # 'Neative' is a typo in the UCI file
            label=aliases.get(label,label)
            if text and label in LABELS: rows.append((text,label))
    if not rows: raise ValueError('No valid labelled rows found')
    return rows

def tokens(text): return TOKEN_RE.findall(text.lower())

def char_features(text, n=3):
    s=' '.join(tokens(text))
    return Counter(s[i:i+n] for i in range(max(0,len(s)-n+1)))

class CharNgramNB:
    def __init__(self, n=3, alpha=0.5): self.n=n; self.alpha=alpha
    def features(self, text): return char_features(text,self.n)
    def fit(self, rows):
        self.classes=sorted({y for _,y in rows}); self.prior=Counter(y for _,y in rows)
        self.vocab=set(); self.counts={y:Counter() for y in self.classes}; self.total=Counter()
        for x,y in rows:
            feats=self.features(x); self.vocab.update(feats)
            self.counts[y].update(feats); self.total[y]+=sum(feats.values())
        self.vocab_size=max(1,len(self.vocab)); self.nrows=len(rows); return self
    def predict_one(self, text):
        feats=self.features(text); denom={c:self.total[c]+self.alpha*self.vocab_size for c in self.classes}
        scores={}
        for c in self.classes:
            score=math.log(self.prior[c]/self.nrows)
            for feat,count in feats.items(): score += count*math.log((self.counts[c][feat]+self.alpha)/denom[c])
            scores[c]=score
        return max(scores,key=scores.get)
    def predict(self, texts): return [self.predict_one(x) for x in texts]

def split_rows(rows, test_fraction=.25, seed=17):
    rng=random.Random(seed); groups=defaultdict(list)
    for row in rows: groups[row[1]].append(row)
    train=[]; test=[]
    for label, items in groups.items():
        rng.shuffle(items); cut=max(1,int(len(items)*(1-test_fraction))) if len(items)>1 else len(items)
        train.extend(items[:cut]); test.extend(items[cut:])
    rng.shuffle(train); rng.shuffle(test)
    if not test: raise ValueError('Need at least two examples per class for a test split')
    return train,test

def metrics(y_true,y_pred):
    labels=sorted(set(y_true)|set(y_pred)); per={};
    for c in labels:
        tp=sum(a==c and b==c for a,b in zip(y_true,y_pred)); fp=sum(a!=c and b==c for a,b in zip(y_true,y_pred)); fn=sum(a==c and b!=c for a,b in zip(y_true,y_pred))
        p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0
        per[c]=2*p*r/(p+r) if p+r else 0
    acc=sum(a==b for a,b in zip(y_true,y_pred))/len(y_true)
    return {'accuracy':acc,'macro_f1':sum(per.values())/len(per),'per_class_f1':per,'n':len(y_true)}

def perturb(text, mode):
    """Deterministic stress transformations; not claimed to model all natural spelling."""
    words=text.split()
    if mode=='repeat': return re.sub(r'([a-z])\1+',r'\1\1',text.lower())
    if mode=='drop_vowels': return re.sub(r'(?<=[a-z])[aeiou](?=[a-z])','',text.lower())
    if mode=='spacing': return '  '.join(words).lower()
    if mode=='case': return text.upper()
    if mode=='swap_adjacent':
        out=[]
        for w in words:
            if len(w)>4: w=w[:2]+w[3]+w[2]+w[4:]
            out.append(w)
        return ' '.join(out)
    raise ValueError(f'Unknown perturbation: {mode}')

def ece_proxy(y_true, y_pred):
    """Prediction-only confidence proxy: deliberately reports no calibrated probabilities."""
    # A hard-label model has no probability output; return null rather than invent calibration.
    return None

class DatasetAuditAgent:
    def run(self, rows):
        labels=Counter(y for _,y in rows); duplicates=Counter(x.strip().lower() for x,_ in rows)
        return {'records':len(rows),'label_counts':dict(labels),'duplicate_text_groups':sum(v>1 for v in duplicates.values()),'empty_texts':sum(not x.strip() for x,_ in rows)}
class ExperimentAgent:
    def run(self, rows, seed=17):
        train,test=split_rows(rows,seed=seed); model=CharNgramNB().fit(train)
        clean=model.predict([x for x,_ in test]); result={'clean':metrics([y for _,y in test],clean),'stress':{}}
        for mode in ('repeat','drop_vowels','spacing','case','swap_adjacent'):
            pred=model.predict([perturb(x,mode) for x,_ in test]); result['stress'][mode]=metrics([y for _,y in test],pred)
        result['metadata']={'train_n':len(train),'test_n':len(test),'seed':seed,'model':'character 3-gram multinomial Naive Bayes','calibration':'not measured: model interface emits hard labels only'}
        return result
class QualityAgent:
    def run(self, result):
        clean=result['clean']; stress=result['stress']
        return {'passed':clean['n']>0 and all(0<=v['accuracy']<=1 and 0<=v['macro_f1']<=1 for v in [clean,*stress.values()]),'clean_macro_f1':clean['macro_f1'],'worst_stress_macro_f1':min(v['macro_f1'] for v in stress.values()),'macro_f1_drop_max':clean['macro_f1']-min(v['macro_f1'] for v in stress.values())}

def run_pipeline(csv_path, output_path, seed=17):
    rows=load_csv(csv_path); audit=DatasetAuditAgent().run(rows); result=ExperimentAgent().run(rows,seed); quality=QualityAgent().run(result)
    payload={'project':'ROMAN-ROBUST','dataset_audit':audit,'experiment':result,'quality_audit':quality,'disclaimer':'Benchmark results depend on the selected dataset snapshot and split. Not a production moderation system.'}
    Path(output_path).parent.mkdir(parents=True,exist_ok=True); Path(output_path).write_text(json.dumps(payload,indent=2),encoding='utf-8')
    return payload
