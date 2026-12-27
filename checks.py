import numpy as np
from readers import predict,P
rng=np.random.default_rng(42)
train=[tuple(rng.normal(size=(n,9)).astype('f') for _ in range(3)) for n in [30,10]]
g=dict(x=rng.normal(size=(5,9)).astype('f'),e=rng.normal(size=(5,9)).astype('f'))
x,e,y=[np.concatenate([u]+[v]*10) for u,v in zip(*train)]
W,a,b=P.ridge(x,y,.01)
np.testing.assert_allclose(predict(train,[g],g,'linear')[0],(g['x']-a)@W+b,atol=1.e-5)
def center(x,a):
 mu=x.mean(0)
 s=np.sqrt(((x-mu)**2).sum(1).mean())
 return (x-mu)/s,(a-mu)/s
def features(x,d):
 return np.column_stack((x,(x[:,:,None]*d[:,None,:]).reshape(len(x),-1)))
xx,u=center(x,g['x']);dd,v=center(x-e,g['x']-g['e'])
z=features(xx,dd).astype(float);lam=.01*(z**2).sum(1).mean()
zc=z-z.mean(0)
w=np.linalg.solve(zc.T@zc+lam*np.eye(z.shape[1]),zc.T@(y-y.mean(0)))
expected=(features(u,v)-z.mean(0))@w+y.mean(0)
pr=predict(train,[g],g,'history')
np.testing.assert_allclose(pr[0],expected,atol=1.e-5)
assert not np.allclose(pr[0],pr[2])
print('Linear matches expanded original ridge. History matches explicit interaction features. Trace swap changes writes.')
