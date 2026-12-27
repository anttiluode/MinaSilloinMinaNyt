"""Run from this directory. Sibling project roots may be set via ANTTI_ROOT."""
import os,sys,json
from pathlib import Path
from types import SimpleNamespace
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1')
sys.dont_write_bytecode=True
root=Path(os.environ.get('ANTTI_ROOT','D:/anttiluode'))
sys.path.insert(0,str(root/'RegisterLens'))
import confirm as C
from confirm import RL,MX,P,Dt,L,say
import numpy as np
import torch
cache=Path(os.environ.get('MINA_CACHE','../../work/mina'))
cache.mkdir(exist_ok=True,parents=True)
seeds=[7,17,37]
def prepare(lm,seed):
 m=P.Machine(lm,SimpleNamespace(seed=seed,vocab=3000,lams=RL.LAMS,tiny=False),RL.HERE)
 tasks=C.comps(m)
 ban=set(C.INTER)
 for spec in Dt.COMPOSITES.values():
  for x,acc in spec['items']: ban.update([x,*acc])
 old=json.loads((root/'RegisterLens/runs/results.json').read_text(encoding='utf8'))
 for key in RL.COMPS:ban.update(old['comps'][key]['intermediate'])
 for x,y,_ in Dt.R['young']:ban.update([x,y])
 steps=[]
 for name,(items,f1,f2) in tasks.items():
  frames=[f1(i,x) for i,(x,_) in enumerate(items)]
  state=m.run(frames,read=[16,24])['states']
  words=[w or 'thing' for w in m.decode(frames)]
  for (x,acc),w in zip(items,words):ban.update([x,w,*acc])
  steps.append((name,items,state,words,f2))
 ban={str(w).lower() for w in ban}
 blocked=ban|{w.lower() for fam in Dt.SEQUENCES.values() for w in fam[0]}|{w.lower() for pairs in Dt.R.values() for x,y,_ in pairs for w in (x,y)}
 vocab=json.loads((root/'ProceduralAImemory/data/words.json').read_text(encoding='utf8'))['w']
 m.vocab=[w for w in vocab if w.isalpha() and w.lower() not in blocked][:3000]
 order=m.rng.permutation(len(m.vocab));n=len(order)//8
 train=[]; test={}
 def extract(rows,ys,kind):
  rr=m.run(rows,read=[16,24]);st=rr['states']
  if kind=='test':
   test.update(x=st[24],e=st[16],words=ys)
   return
  ok=np.array([m.hit(t,[y]) for t,y in zip(rr['top'],ys)])
  labels=[y for y,o in zip(ys,ok) if o]
  assert not ban.intersection(y.lower() for y in labels)
  train.append((st[24][ok],st[16][ok],m.word_states(labels)))
  say(seed,kind,len(labels),'of',len(ys))
 for key,indices in [('fit',order[2*n:]),('val',order[n:2*n]),('test',order[:n])]:
  ws=[m.vocab[i] for i in indices]
  rows=[m.op_frame('same',m.copy_demos({w}),w) for w in ws]
  if key!='val':extract(rows,ws,key)
 # Advance the prompt generator as in the original validation/test sweeps.
 # We use fixed regularization, so no validation-based model selection is needed.
 rows=MX.op_rows(m,ban)
 extract([r for r,y in rows],[y for r,y in rows],'operation')
 exam=[]
 for name,items,st,ws,f2 in steps:
  two=[f2(i,x,w,acc) for i,((x,acc),w) in enumerate(zip(items,ws))]
  copy=[m.op_frame('same',m.copy_demos({w,x}),None) for (x,_),w in zip(items,ws)]
  exam.append(dict(task=name,items=items,x=st[24],e=st[16],words=ws,two=two,copy=copy,oracle=m.word_states(ws)))
 return train,test,exam
if __name__=='__main__':
 lm=L.load()
 say('loaded',lm.dev,lm.dtype)
 for seed in seeds:
  file=cache/f'{seed}.pt'
  if not file.exists():
   torch.save(prepare(lm,seed),file)
   say('saved',seed)
