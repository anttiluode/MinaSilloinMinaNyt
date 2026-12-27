"""Exploratory after seed 7 tied. Reuse the same fitted history reader."""
from readers import *
lm=L.load()
for seed in seeds:
 train,test,exam=torch.load(cache/f'{seed}.pt',map_location='cpu',weights_only=False)
 m=P.Machine(lm,SimpleNamespace(seed=seed,tiny=False),RL.HERE)
 weights=[1,MX.REPEAT]
 mu=sum((x-e).astype(float).sum(0)*w for (x,e,y),w in zip(train,weights))/sum(len(x)*w for (x,e,y),w in zip(train,weights))
 variants=[]
 for shift in [0,1,2]:
  for i,g in enumerate(exam):
   other=exam[(i+shift)%3]
   trace=other['x']-other['e']
   donor=trace[np.arange(len(g['x']))%len(trace)] if shift else mu
   variants.append(dict(x=g['x'],e=g['x'].astype(float)-donor))
 pr=predict(train,variants,test,'history')
 rows=[]
 for j,(wr,g) in enumerate(zip(pr,exam*3)):
  a=m.run(g['two'],writes=list(wr))['top']
  c=m.run(g['copy'],writes=list(wr))['top']
  for (x,acc),word,t,q in zip(g['items'],g['words'],a,c):
   rows.append(dict(seed=seed,task=g['task'],item=x,arm=['mean_trace','other_1','other_2'][j//3],intermediate=word,answer_token=int(t),copy_token=int(q),compose=int(m.hit(t,acc)),copy=int(q==lm.first(word))))
 with open(f'extra{seed}.csv','w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
 say(seed,'extra done')
