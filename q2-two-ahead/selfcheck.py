"""Not registered. The author's own second look at q2, sharing no code with analyze.py: the Rust controller, other draws of
the tokens, four lengths of stream. Same author, same data: it is not the reproduction the closings wait for.
Run from the root of the repository."""
import json,subprocess,numpy as np
d=json.load(open('q2-two-ahead/results/data.json'));D=[16<<k for k in range(10)]
arms={'now-1':(16,500,16,1),'now-2':(16,500,16,2),'calm-1':(64,2000,64,1),'calm-2':(64,2000,64,2)}
H=[1024,2048,8192,32768]
rng=np.random.default_rng(987654);lines=[];meta=[]
for i,r in enumerate(d['rows']):
    b=np.array(r['bits_e4'])/10.;y=b.mean(1);draw=rng.integers(0,32,H[-1])
    for p in 10**np.linspace(-6,-1,16):
        c=[int(round(1000*p*n)) for n in D];t=y+c
        if t.argmin() in(0,9): continue
        for a,(w,sh,mr,re) in arms.items():
            m=np.rint(np.stack([b[:,draw[k:k+w]].mean(1) for k in range(0,H[-1],w)])).astype(int)
            lines.append(f"{mr};{sh};{re};{','.join(map(str,c))};"+'|'.join(','.join(map(str,x)) for x in m));meta.append((i,a,w,t-t.min()))
o=subprocess.run(['cargo','run','-q','--release','--example','levels'],input='\n'.join(lines),capture_output=True,text=True).stdout.split()
assert len(o)==len(meta)
L={}
for l,(i,a,w,x) in zip(o,meta):
    u=x[np.array(l.split(','),int)]/1000
    for h in H: L.setdefault((h,a,i),[]).append(u[:h//w].mean())
L={k:np.mean(v) for k,v in L.items()};R=d['rows'];B=np.random.default_rng(5)
def cmp(h,a,b,block=False):
    pt,bt=[],[]
    for c in('code','log'):
        g={}
        for i,r in enumerate(R):
            if r['corpus']==c and (h,a,i) in L: g.setdefault(r['source'] if c=='code' or block else i,[]).append(L[h,b,i]-L[h,a,i])
        g=[np.array(v) for v in g.values()];pt.append(np.concatenate(g).mean())
        bt.append([np.concatenate([g[j] for j in B.integers(0,len(g),len(g))]).mean() for _ in range(2000)])
    return round(np.mean(pt),3),np.round(np.percentile(np.mean(bt,0),[2.5,97.5]),3).tolist(),'code/log',np.round(pt,3).tolist()
for h in H:
    for n,a,b in(('H1','now-1','now-2'),('H2','calm-1','calm-2'),('H3','now-1','calm-2')): print(h,n,*cmp(h,a,b))
print('log drawn by repository:',[cmp(8192,a,b,True)[:2] for a,b in(('now-1','now-2'),('calm-1','calm-2'),('now-1','calm-2'))])
