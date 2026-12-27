import csv,json,statistics as st
from pathlib import Path
seeds=[7,17,37]
data=[row for seed in seeds for row in csv.DictReader(open(f'items{seed}.csv'))]
arms=list(dict.fromkeys(r['arm'] for r in data))
tasks=list(dict.fromkeys(r['task'] for r in data))
assert len(arms)==8 and len(tasks)==3
plain=[json.loads(Path(f'copy{s}.json').read_text()) for s in seeds]
def score(a,t,s,k):
 rows=[r for r in data if r['arm']==a and r['task']==t and r['seed']==str(s)]
 assert len(rows)==len(set(r['item'] for r in rows)) or t=='next of next'
 return st.mean(int(r[k]) for r in rows)
def vec(a,k):
 return [st.mean(score(a,t,s,k) for s in seeds) for t in tasks]
with open('summary.csv','w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['arm',*tasks,'composition','computed copy','noun copy',*[f'seed {s}' for s in seeds]])
 for a in arms:
  v=vec(a,'compose')
  row=[*v,st.mean(v),st.mean(vec(a,'copy')),st.mean(x[a] for x in plain) if a in plain[0] else None,*[st.mean(score(a,t,s,'compose') for t in tasks) for s in seeds]]
  print(a,*['-' if x is None else round(x,4) for x in row])
  w.writerow([a,*row])
for a in ['linear','quadratic','swapped','additive']:
 d=[x-y for x,y in zip(vec('history','compose'),vec(a,'compose'))]
 print(a,'difference',round(st.mean(d),5),'wins',sum(x>0 for x in d))
print('computed copy gain',st.mean(vec('history','copy'))-st.mean(vec('linear','copy')))
