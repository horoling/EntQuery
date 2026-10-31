#!/usr/bin/env python3
"""Run the current noisy online loop with geometry-first final certification.

This is an evaluation driver. Simulated utility/noise remain outside the learner.
Question policies are the unchanged 2026-10-31 dynamic-credit implementation.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import zlib

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['VECLIB_MAXIMUM_THREADS']='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'python'))
import numpy as np
from entquery_extended_runtime import Bridge,DEFAULTS,NoiseStop,risk_stages


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


def run_one(args,C,trial,config):
    folder=args.out/f'trial{trial:03d}';folder.mkdir(exist_ok=False)
    tag=zlib.crc32(args.dataset.encode())&0x7fffffff
    # The simulator owns these; neither the question selector nor auditor sees u.
    u=np.random.default_rng([42,999,trial,tag]).dirichlet(np.ones(C.shape[1]))
    values=C@u;truth=int(np.argmax(values))
    noise=np.random.default_rng([42,trial,0x534f4654,5,tag])
    stop=NoiseStop(ROOT/'build/rejection_auditor',args.out/'risk/stages.txt',C,args.data,
                   folder/'audits',19261871+tag+104729*trial,config)
    cache=args.cache_dir/f'{args.dataset}_{trial}_{config["M"]}.bin'
    trace=[];start=time.perf_counter();returned=None
    with (folder/'backend.log').open('w') as log:
        bridge=Bridge(ROOT/'build'/('smc_'+args.policy),args.dataset,args.data,trial,config,cache,log)
        try:
            state=bridge.request('state')
            save(folder/'initial.json',dict(state=state,activity=bridge.request('activity')))
            while True:
                repeats=sum(r['gap']==0 for r in trace)
                decision=stop.check(state,trace) if 10*repeats<=len(trace) else dict(action='continue')
                if decision['action'] in ('return','abstain_compute_budget') or len(trace)>=config['qmax']:
                    returned=stop.certified_candidate if decision['action']=='return' else None
                    status='certified' if returned is not None else 'abstained_compute_budget' if decision['action']=='abstain_compute_budget' else 'abstained_qmax'
                    break
                q=bridge.request('choose');scheduling=bridge.request('credit_details')
                a,b=q['pa'],q['pb'];flip=bool(noise.random()>=1-config['theta'])
                plus=bool(values[a]>=values[b])!=flip
                bridge.request(f'observe {a} {b} {int(plus)}');state=bridge.request('state')
                activity=bridge.request('activity')
                if state.get('needs_reseed',False) or activity['recovered_inactive']:
                    raise RuntimeError('noisy posterior/activity invariant violated')
                trace.append(dict(t=len(trace)+1,pa=a,pb=b,plus=int(plus),flip=flip,gap=q['gap'],
                    reason=q['reason'],sampled_gain=q['gain'],p_plus=q['p_plus'],
                    winner_after=state['winner'],posterior_after=state['posterior'],
                    bank_min_after=state['bank_min'],activity=activity,scheduling=scheduling))
                with (folder/'trace.jsonl').open('a') as f:f.write(json.dumps(trace[-1])+'\n')
        finally:bridge.close()
    normals=[]
    for row in trace:
        w=C[row['pa']]-C[row['pb']];w/=np.max(np.abs(w))
        gap=next((len(normals)-j-1 for j in range(len(normals)-1,-1,-1)
            if min(np.max(abs(w-normals[j])),np.max(abs(w+normals[j])))<=1e-6),-1)
        if gap!=row['gap']:raise RuntimeError('semantic repeat accounting mismatch')
        normals.append(w)
    repeats=sum(r['gap']==0 for r in trace)
    if returned is not None and 10*repeats>len(trace):raise RuntimeError('terminal quota violated')
    result=dict(dataset=args.dataset,trial=trial,policy=args.policy,config=config,Q=len(trace),
        returned=returned,truth=truth,correct=int(returned==truth),abstain=int(returned is None),
        immediate_repeats=repeats,terminal_ratio_ok=10*repeats<=len(trace),status=status,
        audits=stop.events,wall_s=time.perf_counter()-start)
    save(folder/'result.json',result)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True,help='Float32-compatible text: first line n d, then n rows.')
    ap.add_argument('--dataset',required=True,help='Stable label used by historical paired seeds.')
    ap.add_argument('--trials',default='0,1,2')
    ap.add_argument('--policy',choices=['priority','hard','dynamic'],default='dynamic')
    ap.add_argument('--certification',choices=['auto','sampling'],default='auto')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--cache-dir',type=Path)
    ap.add_argument('--particles',type=int,default=100000)
    ap.add_argument('--theta',type=float,default=.05)
    ap.add_argument('--lambda',dest='lambda_',type=float,default=2.)
    ap.add_argument('--geometry-budget-s',type=float,default=5.)
    ap.add_argument('--geometry-max-cells',type=int,default=20000)
    args=ap.parse_args()
    if not 0<args.theta<.5:ap.error('This current noisy driver requires 0 < theta < .5.')
    if args.particles<5 or args.particles%5:ap.error('particles must be positive and divisible by five')
    trials=list(map(int,args.trials.split(',')))
    if len(trials)!=len(set(trials)) or any(t<0 for t in trials):ap.error('use distinct nonnegative trial IDs')
    args.data=args.data.resolve();C=np.loadtxt(args.data,skiprows=1,dtype=np.float32).astype(float)
    header=tuple(map(int,args.data.read_text().splitlines()[0].split()))
    if C.shape!=header:ap.error('database shape does not match header')
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    args.cache_dir=(args.cache_dir or args.out/'prior_cache').resolve();args.cache_dir.mkdir(parents=True,exist_ok=True)
    config=dict(DEFAULTS,theta=args.theta,M=args.particles,lambda_=args.lambda_,certification=args.certification,
                geometry_budget_s=args.geometry_budget_s,geometry_max_cells=args.geometry_max_cells)
    risk_stages(args.out/'risk',config['delta'])
    save(args.out/'config.json',dict(config=config,dataset=args.dataset,policy=args.policy,trials=trials))
    results=[]
    for trial in trials:
        r=run_one(args,C,trial,config);results.append(r)
        print(json.dumps({k:r[k] for k in ['dataset','trial','Q','correct','abstain','immediate_repeats','wall_s']}),flush=True)
        total=sum(x['Q'] for x in results);rep=sum(x['immediate_repeats'] for x in results)
        save(args.out/'summary.json',dict(users=len(results),mean_Q=total/len(results),correct=sum(x['correct'] for x in results),
            abstentions=sum(x['abstain'] for x in results),Q=total,R=rep,immediate_repeat_rate=rep/total if total else 0.,
            terminal_violations=sum(not x['terminal_ratio_ok'] for x in results),
            audit_seconds=sum(e['seconds'] for x in results for e in x['audits']),
            geometry_returns=sum(e['status']=='certified_geometry' for x in results for e in x['audits'])))


if __name__=='__main__':main()
