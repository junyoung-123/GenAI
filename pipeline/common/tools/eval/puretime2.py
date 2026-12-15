import re
W=['robothand_v','zedtripod_v','laptop_v','jetson_v']; SRV={'3','6','7','12'}
segs={}
for w in W:
    rows=[(l.split()[0],int(l.split()[1])) for l in open(f'{w}/timing.log')]
    segs[w]=[(rows[i][0],rows[i][1],rows[i+1][1]) for i in range(len(rows)-1) if rows[i][0]!='end']
jobs=sorted((t1,t0,w,st) for w in W for st,t0,t1 in segs[w] if st in SRV); prev=0; work={}
for t1,t0,w,st in jobs: work[(w,st,t0)]=t1-max(t0,prev); prev=t1
res={}
for w in W:
    occ=[]; cur=None
    for l in open(f'v_{w}.log'):
        m=re.match(r'== \[(\d+)\]',l)
        if m: cur=[m.group(1),0]; occ.append(cur)
        m2=re.search(r'\[gpu\] waited (\d+) s',l)
        if m2 and cur: cur[1]+=int(m2.group(1))
    lastw={}
    for st,wt in occ: lastw[st]=wt
    last={}
    for st,t0,t1 in segs[w]: last[st]=(t0,t1)
    p={}
    for st,(t0,t1) in last.items():
        p[st]=work[(w,st,t0)] if st in SRV else (t1-t0-lastw.get(st,0))
    res[w]=p
    tot=sum(p.values())
    print(w, 'total %.1f min'%(tot/60), {k:round(v/60,1) for k,v in sorted(p.items(),key=lambda x:int(x[0]))})
