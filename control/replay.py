"""End-to-end, CPU-only reproduction. No download and no writes outside run folders and temp."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import argparse, json, csv, shutil, sys, tempfile, subprocess
from simulator import make
from blind import discover,learn,compile_program
from frozen_numpy import dense,sensor,unit,execute
import numpy as np

HERE=Path(__file__).resolve().parent

def deploy(model,memory,x):
    # Same isolated execution protocol as in the experiment. The temporary working folder
    # contains no history, word strings, hidden actions, reader, encoder or evaluation targets.
    p=sensor(x.reshape(-1,2,12),model).reshape(*x.shape[:3],72)
    d={k:v for k,v in model.items()if k.startswith(('gate','out'))}
    with tempfile.TemporaryDirectory()as folder:
        path=Path(folder)
        for name in ('thirty_only.py','frozen_numpy.py'):
            shutil.copyfile(HERE/name,path/name)
        np.savez(path/'pack.npz',p=p,**d,**memory)
        subprocess.run([sys.executable,'-B','thirty_only.py'],cwd=path,check=True)
        return dense(path/'reply.npz'),p

def grade(s,trace,bank,held,reply,p,secret,out):
    order,labels,vel,event,names=secret
    evidence=np.bincount(30*held+labels,minlength=900).reshape(30,30)
    addr=evidence.argmax(1)
    assert len(set(addr))==30
    gold=order[addr]
    with open(out/'translation.csv','w',newline='',encoding='utf-8-sig')as f:
        w=csv.writer(f)
        w.writerow(['internal','predicted_code','predicted_word','gold','correct','count'])
        for k,j in enumerate(trace[0]['code']):
            w.writerow([k,j,names[j],names[gold[k]],int(j==gold[k]),evidence[k].sum()])
    summaries=[]
    for kind in dict.fromkeys(r['mode']for r in trace):
        rows=[r for r in trace if r['mode']==kind]
        accepted=sum(r['found']==1 for r in rows)
        right=sum(np.array_equal(r['code'],gold)for r in rows)
        summaries.append(dict(mode=kind,n=len(rows),queries=sum(r['steps']for r in rows),
                              max=max(r['steps']for r in rows),right=right,wrong=accepted-right,
                              rejected=len(rows)-accepted,timeout=sum(r['found']==-1 for r in rows)))
    target=vel[event]
    cases=[]
    for k,y in reply.items():
        if not k.endswith('_0'):continue
        e=np.linalg.norm(target-y,axis=-1)
        ok=e<=.1
        cases.append(dict(mode=k[:-2],total=e.size,items=int(ok.sum()),programs=int(ok.all((1,2)).sum()),
                          max_error=float(e.max()),mae=float(e.mean())))
    spec=dict(seed=s,clusters=len(bank['key']),purity=float(evidence.max(1).sum()/len(labels)),
              translation=summaries,execution=cases)
    (out/'metrics.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
    return spec

def run(s,args):
    out=Path(args.out)/str(s)
    out.mkdir(exist_ok=True,parents=True)
    camera,calibration,(g,t,x),key=make(s)
    if args.train:
        from train_net import train
        model=train(s,camera['train'])
    else:
        model=dense(HERE/'weights'/f'{s}.npz')
    assert sum(v.size for v in model.values())==9508
    bank=discover({k:v for k,v in camera.items()if k!='held'},model)
    trace=learn(s,model,bank,calibration,args.panels)
    (out/'queries.json').write_text(json.dumps(trace,ensure_ascii=False),encoding='utf-8')
    # Precommitted to the first calibration rule. Never select a book using test success.
    code=trace[0]['code']
    if code is None:raise RuntimeError('First calibration did not identify a unique book')
    memory=compile_program(s,bank,code,g,t)
    reply,p=deploy(model,memory,x)
    held=(unit(sensor(camera['held'],model).reshape(-1,72))@bank['key'].T).argmax(1)
    spec=grade(s,trace,bank,held,reply,p,key,out)
    if args.keep:
        np.savez_compressed(out/'programs.npz',**memory)
    print(s,'clusters',len(bank['key']),'books',spec['translation'][0]['right'],'per',args.panels,
          'programs',spec['execution'][0]['programs'],'per',len(g),flush=True)
    return spec

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=6201,choices=range(6201,6209))
    parser.add_argument('--all',action='store_true',help='run all eight frozen sensors')
    parser.add_argument('--panels',type=int,default=64,help='number of calibration programs per sensor, 1 to 64')
    parser.add_argument('--out',default='replay_results')
    parser.add_argument('--train',action='store_true',help='retrain with torch, optional')
    parser.add_argument('--keep',action='store_true',help='save the actual program tensors')
    args=parser.parse_args()
    if not 1<=args.panels<=64:parser.error('Choose 1 through 64 panels')
    seeds=range(6201,6209)if args.all else [args.seed]
    reports=[run(s,args)for s in seeds]
    res={}
    for j in range(len(reports[0]['translation'])):
        a=[spec['translation'][j]for spec in reports]
        n=sum(x['n']for x in a)
        kind=a[0]['mode']
        res[kind]=dict(right=sum(x['right']for x in a),n=n,mean=sum(x['queries']for x in a)/n,
                       max=max(x['max']for x in a),wrong=sum(x['wrong']for x in a))
        print('align',kind,res[kind])
    for j in range(len(reports[0]['execution'])):
        a=[spec['execution'][j]for spec in reports]
        kind=a[0]['mode']
        res[kind]=dict(items=sum(x['items']for x in a),total=sum(x['total']for x in a),
                       programs=sum(x['programs']for x in a),program_count=128*len(a),
                       worst=max(x['max_error']for x in a))
        print('execute',kind,res[kind])
    (Path(args.out)/'summary.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
if __name__=='__main__':main()
