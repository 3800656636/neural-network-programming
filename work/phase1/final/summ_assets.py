import json,collections,pathlib as p
D=p.Path('final/asset');a=json.loads((D/'index.json').read_text())
b=[(x['n'].split('/assets/',1)[1],x['o'],x['c'],x['s'],x['crc'])for x in a if '/assets/'in x['n']]
del a
c=collections.defaultdict(list)
for n,o,s,_,_ in b:c[n.split('/')[0]].append((n,o,s))
for k,v in c.items():print(k,len(v),min(r[1]for r in v)//1000000,max(r[1]for r in v)//1000000,sum(r[2]for r in v)//1000000,v[0][0][:95])
with open(D/'small.jsonl','w')as g:
 for f in b:g.write(json.dumps(f)+'\n')

