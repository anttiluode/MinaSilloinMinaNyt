"""Post hoc. In predict(), D = X-E. Substituting E'=X-E gives D'=E."""
from readers import *
lm=L.load()
for seed in seeds:
 train,test,exam=torch.load(cache/f'{seed}.pt',map_location='cpu',weights_only=False)
 m=P.Machine(lm,SimpleNamespace(seed=seed,tiny=False),RL.HERE)
 def adapt(g):return dict(x=g['x'],e=g['x'].astype(float)-g['e'])
 pr=predict([(x,x.astype(float)-e,y) for x,e,y in train],[adapt(g) for g in exam],adapt(test),'history')
 rows=[]
 for j,(wr,g) in enumerate(zip(pr[:3]+pr[4:],exam*2)):
  a=m.run(g['two'],writes=list(wr))['top']
  c=m.run(g['copy'],writes=list(wr))['top']
  for (x,acc),word,t,q in zip(g['items'],g['words'],a,c):
   rows.append(dict(seed=seed,task=g['task'],item=x,arm=['early_gate','early_swap'][j//3],intermediate=word,answer_token=int(t),copy_token=int(q),compose=int(m.hit(t,acc)),copy=int(q==lm.first(word))))
 with open(f'gate{seed}.csv','w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
 say(seed,'gate done')
