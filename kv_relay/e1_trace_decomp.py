import json,sys,random,math,collections
R=collections.defaultdict(dict)
for l in open(sys.argv[1],encoding='utf-8'):
    r=json.loads(l); R[(r['dataset'],r['idx'])][r['setting']]=r
def d(P,a,b):
    n=len(P); x=[v[a]['em']-v[b]['em'] for v in P]; rng=random.Random(0)
    bs=sorted(100*sum(rng.choices(x,k=n))/n for _ in range(4000)); w=sum(t>0 for t in x); l=sum(t<0 for t in x)
    p=min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l)) if w+l else 1
    return f'{100*sum(x)/n:+.1f} [{bs[100]:+.1f},{bs[-101]:+.1f}] {w}:{l} p={p:.3f}'
for sc in ('lex','ans'):
  for ds in ('squad_n512','hotpot_n512'):
    P=[v for k,v in R.items() if k[0]==ds and all(f'{x}_{sc}' in v for x in ('kv','re','txt'))]
    print(ds,sc,'n',len(P),'| KV-text',d(P,f'kv_{sc}',f'txt_{sc}'),'| evidence trace kv-re',d(P,f'kv_{sc}',f're_{sc}'),'| rest re-txt',d(P,f're_{sc}',f'txt_{sc}'))
    if sc=='lex':
        mis=[v for v in P if 'kv_ans' in v and not set(v['kv_ans']['sentences'])&set(v['kv_lex']['sentences'])]
        hit=[v for v in P if 'kv_ans' in v and set(v['kv_ans']['sentences'])&set(v['kv_lex']['sentences'])]
        for nm,Q in (('answer sentence dropped',mis),('answer sentence kept',hit)): print('    ',nm,'n',len(Q),'| kv-re',d(Q,'kv_lex','re_lex'),'| re-txt',d(Q,'re_lex','txt_lex'))
