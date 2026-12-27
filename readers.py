"""Evaluate saved local traces. Only load caches created by prepare.py."""
from prepare import *
import csv
torch.set_num_threads(5)
def kernel(x,e,a,b,w,mode):
 def gram(u,v):
  mu=w@u
  u=u-mu;v=v-mu
  scale=w@u.square().sum(1)
  return u@u.T/scale,v@u.T/scale
 X,A=gram(x,a)
 if mode in ('linear','copyonly'):return X,A
 if mode=='early':return gram(e,b)
 if mode=='quadratic':return X*(1+X),A*(1+A)
 D,B=gram(x-e,a-b)
 if mode=='additive':return X+D,A+B
 assert mode=='history'
 return X*(1+D),A*(1+B)
def predict(train,exam,test,mode):
 raw=train[:1] if mode=='copyonly' else train
 x,e,y=[torch.tensor(np.concatenate(v),dtype=torch.float64) for v in zip(*raw)]
 w=torch.ones(len(x),dtype=torch.float64);w[len(train[0][0]):]=MX.REPEAT
 batches=exam+[test]
 if mode=='history':
  # Keep the endpoint and replace only D with a different item's D.
  batches+= [dict(x=g['x'],e=g['x']-np.roll(g['x']-g['e'],1,axis=0)) for g in exam]
 a,b=[torch.tensor(np.concatenate([g[k] for g in batches]),dtype=torch.float64) for k in ('x','e')]
 K,H=kernel(x,e,a,b,w/w.sum(),mode)
 lam=.1 if mode=='copyonly' else .01
 K.diagonal().add_(lam*((w/w.sum())@K.diag())/w)
 # Unpenalized intercept via KKT system reduced to two Cholesky solves.
 chol=torch.linalg.cholesky(K)
 z=torch.cholesky_solve(torch.ones_like(w[:,None]),chol)
 intercept=(z.T@y)/z.sum()
 pred=torch.cholesky_solve(H.T.contiguous(),chol).T@(y-intercept)+intercept
 assert torch.isfinite(pred).all()
 return np.split(pred.float().numpy(),np.cumsum([len(g['x']) for g in batches])[:-1])
def evaluate(lm,seed):
 train,test,exam=torch.load(cache/f'{seed}.pt',map_location='cpu',weights_only=False)
 m=P.Machine(lm,SimpleNamespace(seed=seed,tiny=False),RL.HERE)
 rows=[];plain={}
 def score(mode,writes):
  for g,wr in zip(exam,writes):
   a=m.run(g['two'],writes=list(wr))['top']
   c=m.run(g['copy'],writes=list(wr))['top']
   for (x,acc),word,t,q in zip(g['items'],g['words'],a,c):
    rows.append(dict(seed=seed,task=g['task'],item=x,arm=mode,intermediate=word,answer_token=int(t),copy_token=int(q),
        compose=int(m.hit(t,acc)),copy=int(q==lm.first(word))))
  say(seed,mode,[(g['task'],round(np.mean([r['compose'] for r in rows if r['arm']==mode and r['task']==g['task']]),3)) for g in exam])
 score('oracle',[g['oracle'] for g in exam])
 # Identical neutral-slot copy frames for every reader.
 m.vocab=test['words']
 copies=[m.op_frame('same',m.copy_demos({w}),None) for w in m.vocab]
 for mode in ['copyonly','linear','early','quadratic','additive','history']:
  pr=predict(train,exam,test,mode)
  score(mode,pr[:3])
  tops=m.run(copies,writes=list(pr[3]))['top']
  plain[mode]=float(np.mean([m.hit(t,[w]) for t,w in zip(tops,m.vocab)]))
  if mode=='history':score('swapped',pr[4:])
 with open(f'items{seed}.csv','w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
 Path(f'copy{seed}.json').write_text(json.dumps(plain,indent=2))
if __name__=='__main__':
 lm=L.load()
 for seed in seeds:evaluate(lm,seed)
