"""Descriptive post hoc check of how similar the trace is to the endpoint."""
from prepare import *
for seed in seeds:
 train,_,exam=torch.load(cache/f'{seed}.pt',map_location='cpu',weights_only=False)
 x,e=[np.concatenate([u]+[v]*MX.REPEAT).astype(float) for u,v in zip(*train[:2])][:2]
 a,b=[np.concatenate([g[k] for g in exam]) for k in ('x','e')]
 X=a-x.mean(0);D=(a-b)-(x-e).mean(0)
 print(seed,'median centered endpoint vs trace cosine',np.median((X*D).sum(1)/np.linalg.norm(X,axis=1)/np.linalg.norm(D,axis=1)))
