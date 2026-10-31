"""Parameter interfaces and certified stopping for the current online loop.

Noisy four-attribute returns prefer exact geometry, with fresh fixed-history
sampling as a fallback. Clean returns require rational cone certificates covering
EVERY database candidate, rather than empirical posterior concentration.
"""
from fractions import Fraction
import json
import math
from pathlib import Path
import selectors
import subprocess
import time

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom

from entquery_certified_stop import AuditSession, save
from study_entquery_sampling_cert import groups_from_rows, lower_bound
from entquery_geometry_certificate import GeometryAuditor


DEFAULTS = dict(theta=.05, M=100000, top_k=32, lambda_=2., alpha=.5,
                gap=2, delta=.01, qmax=120, certification='auto',
                geometry_budget_s=5., geometry_max_cells=20000)


def risk_stages(directory, delta):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/'stages.txt'
    riskpath=directory/'risk.json'
    if riskpath.exists():
        risk=json.loads(riskpath.read_text());assert risk['delta']==delta
        return path,risk
    error=Fraction(str(delta));p=error*Fraction(9,10);eta=error/10
    # Scale the four checkpoints with the posterior target. Default .01
    # reproduces N=2048/4096/8192/16384 and c=2/12/37/94 exactly.
    Ns=[int(math.ceil(n*.01/delta)) for n in [2048,4096,8192,16384]]
    target=eta/(121*4)
    def certified(n,k):
        if k<0:return True
        a,b=p.numerator,p.denominator;term=pow(b-a,n);total=term
        for j in range(1,k+1):
            term,remainder=divmod(term*(n-j+1)*a,j*(b-a));assert remainder==0
            total+=term
        return total*target.denominator<=pow(b,n)*target.numerator
    stages=[]
    for n in Ns:
        k=int(binom.ppf(float(target),n,float(p)))
        while not certified(n,k):k-=1
        while certified(n,k+1):k+=1
        if k<0:raise RuntimeError('Insufficient predeclared audit checkpoint')
        stages.append(dict(n=n,cutoff=k,integer_verified=True))
    path.write_text('4\n'+''.join(f"{s['n']} {s['cutoff']}\n" for s in stages))
    risk=dict(delta=delta,posterior_error=str(p),MC_error=str(eta),
              per_stage_error=str(target),max_calls=121,stages=stages,
              trigger=1-delta/2,scope='Prior-average; ideal continuous IID RNG / real arithmetic')
    save(riskpath,risk)
    return path,risk


class Bridge:
    def __init__(self,binary,dataset,cpath,trial,config,cache,log):
        command=[str(binary),dataset,str(cpath),str(trial),str(config['M']),'8','16','0']
        import os
        env=os.environ.copy();env['ENTQUERY_SMC_PRIOR_CACHE']=str(cache)
        for key,name in [('theta','ENTQUERY_THETA'),('top_k','ENTQUERY_TOPK'),
                         ('lambda_','ENTQUERY_LAMBDA'),('alpha','ENTQUERY_ALPHA'),('gap','ENTQUERY_GAP')]:
            env[name]=str(config[key])
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      stderr=log,text=True,bufsize=1,env=env)
        self.selector=selectors.DefaultSelector();self.selector.register(self.process.stdout,selectors.EVENT_READ)
        try:self.ready=self.read()
        except BaseException:self.close();raise
    def read(self):
        if not self.selector.select(300):raise TimeoutError('Experimental sampler timed out')
        line=self.process.stdout.readline()
        if not line:raise RuntimeError(f'Experimental sampler exited {self.process.poll()}')
        return json.loads(line)
    def request(self,command):
        self.process.stdin.write(command+'\n');self.process.stdin.flush();return self.read()
    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('quit\n');self.process.stdin.flush();self.process.wait(timeout=5)
            except (BrokenPipeError,subprocess.TimeoutExpired):
                self.process.kill();self.process.wait(timeout=5)
        self.selector.close();self.process.stdout.close();self.process.stdin.close()


class NoiseStop:
    def __init__(self,binary,stages,C,cpath,directory,seed,config,
                 initial_budgets=(.7,2.8),max_internal_s=60.):
        self.binary,self.stages=binary,stages;self.C,self.cpath=C,cpath
        self.directory=Path(directory);self.seed=seed;self.config=config
        self.calls=0;self.events=[];self.certified_candidate=None;self.checked=set()
        self.initial_budgets=initial_budgets;self.max_internal_s=max_internal_s
        self.geometry=None
        if config.get('certification','auto') not in ('auto','sampling'):
            raise ValueError('certification must be auto or sampling')
        self.cutoffs=dict(map(lambda s:tuple(map(int,s.split())),Path(stages).read_text().splitlines()[1:]))
    def check(self,state,rows):
        if self.certified_candidate is not None:raise RuntimeError('Cannot audit after certified return')
        if state['bank_min']<1-self.config['delta']/2:return dict(action='continue',audit=None)
        t=len(rows);candidate=int(state['winner'])
        if t in self.checked or self.calls>=121:raise RuntimeError('Audit risk-call contract violated')
        self.checked.add(t);index=self.calls;self.calls+=1
        begin=time.perf_counter();folder=self.directory/f'audit{index:03d}_q{t}'
        folder.mkdir(parents=True,exist_ok=False)
        groups=groups_from_rows(rows);extra=0;cores=[];geometry=None
        history=folder/'history.txt'
        if self.config.get('certification','auto')=='auto' and self.C.shape[1]==4:
            try:
                if self.geometry is None:self.geometry=GeometryAuditor(self.C)
                geometry=self.geometry.certify(candidate,groups,self.config['theta'],self.config['delta'],
                    budget_s=self.config.get('geometry_budget_s',5.),
                    max_cells=self.config.get('geometry_max_cells',20000))
            except (ArithmeticError,ValueError,RuntimeError,NotImplementedError,TimeoutError,MemoryError) as error:
                geometry=dict(method='exact_geometry',status='geometry_fallback',certified=False,
                              reason=type(error).__name__+': '+str(error))
            save(folder/'geometry_certificate.json',geometry)
        if geometry and geometry['status'] in ('certified_geometry','posterior_below_threshold'):
            history.write_text(f"{t} {candidate} {self.config['theta']:.17g} 0 {len(groups)}\n"+
                               ''.join(f'{a} {b} {p} {m}\n' for a,b,p,m in groups))
            good=geometry['certified']
            if good:self.certified_candidate=candidate
            event=dict(Q=t,candidate=candidate,action='return' if good else 'continue',
                method='exact_geometry',status=geometry['status'],seconds=time.perf_counter()-begin,
                advances=[],geometry=geometry)
            self.events.append(event);save(folder/'event.json',event)
            return dict(action=event['action'],audit=event)
        extra,cores=lower_bound(self.C,groups)
        history.write_text(f"{t} {candidate} {self.config['theta']:.17g} {extra} {len(groups)}\n"+
                           ''.join(f'{a} {b} {p} {m}\n' for a,b,p,m in groups))
        save(folder/'envelope_certificate.json',dict(extra=extra,cores=cores,rational_verified=True))
        seed=self.seed+1_000_000_000_000*index;advances=[]
        with (folder/'stderr.log').open('w') as log:
            session=AuditSession(self.binary,self.cpath,history,self.stages,seed,log)
            try:
                # A computationally incomplete checkpoint is NOT evidence
                # that another user answer is needed. Continue the same IID
                # prefix, bounded at 60 seconds, before making that decision.
                budgets=iter(self.initial_budgets);internal=time.perf_counter()
                while True:
                    try:seconds=next(budgets)
                    except StopIteration:
                        remaining=self.max_internal_s-(time.perf_counter()-internal)
                        if remaining<=0:break
                        accepted=advances[-1]['accepted']
                        next_n=next((n for n in self.cutoffs if n>accepted),None)
                        if next_n is None:break
                        rate=accepted/max(time.perf_counter()-internal,1e-6)
                        seconds=min(remaining,max(.1,min(20.,1.2*(next_n-accepted)/max(rate,1e-6))))
                    result=session.advance(seconds)
                    assert result['candidate']==candidate and result['seed']==seed
                    if advances:
                        old=advances[-1];assert result['attempts']>=old['attempts']
                        assert result['checkpoints'][:len(old['checkpoints'])]==old['checkpoints']
                    for n,x in result['checkpoints']:assert n in self.cutoffs and 0<=x<=n
                    valid=bool(result['checkpoints'] and result['checkpoints'][-1][1]<=self.cutoffs[result['checkpoints'][-1][0]])
                    assert result['certified']==valid
                    advances.append(result)
                    if result['certified'] or result['status']!='compute_budget_exhausted':break
                    # If even the largest future permitted outside count has
                    # already been exceeded, no remaining checkpoint can pass.
                    # This is early rejection only, never an extra acceptance
                    # test or a new error-budget allocation.
                    future=[k for n,k in self.cutoffs.items() if n>result['accepted']]
                    if future and result['outside']>max(future):
                        result['status']='remaining_stages_cannot_pass';break
            finally:session.close()
        good=advances[-1]['certified']
        if good:self.certified_candidate=candidate
        computational_failure=not good and advances[-1]['status'] in ('compute_budget_exhausted','proposal_budget_exhausted')
        action='return' if good else 'abstain_compute_budget' if computational_failure else 'continue'
        event=dict(Q=t,candidate=candidate,action=action,
                   method='rejection_sampling',geometry=geometry,
                   status=advances[-1]['status'],seconds=time.perf_counter()-begin,advances=advances)
        self.events.append(event);save(folder/'event.json',event)
        return dict(action=event['action'],audit=event)


def feasible_interior(C,rows):
    d=C.shape[1]
    V=np.array([(C[r['pa']]-C[r['pb']])*(1 if r['plus'] else -1) for r in rows]).reshape(-1,d)
    scale=np.max(abs(V),axis=1) if len(V) else np.empty(0)
    A=np.vstack([np.c_[-V/scale[:,None],np.ones(len(V))],np.c_[-np.eye(d),np.ones(d)]])
    fit=linprog(np.r_[np.zeros(d),-1.],A_ub=A,b_ub=np.zeros(len(A)),
                A_eq=[np.r_[np.ones(d),0.]],b_eq=[1.],bounds=[(0,None)]*(d+1),method='highs')
    if not fit.success or fit.x[-1]<=0:raise RuntimeError('No positive clean feasible interior')
    u=fit.x[:d];u/=u.sum()
    if len(V) and np.min(V@u)<0:raise RuntimeError('Numerically invalid clean reseed')
    return u


class CleanStop:
    """Cone dual certificates prove c dominates every point on the history set.

    If V contains preferred-minus-other normals, u>=0 and V u>=0.
    A verified lambda>=0 with lambda V <= c-p coordinatewise proves
    (c-p).u>=0. Fractions verify the certificate against binary float32 data.
    One certificate may cover every p <= c-lambda V, speeding verification.
    """
    def __init__(self,C,directory):
        self.C=C;self.directory=Path(directory);self.calls=0;self.events=[]
        self.certified_candidate=None;self.candidate=None;self.covered=None
    def check(self,state,rows):
        if state['bank_min']<.995:return dict(action='continue',audit=None)
        begin=time.perf_counter();c=int(state['winner']);d=self.C.shape[1];n=len(self.C)
        if self.candidate!=c:
            self.candidate=c;self.covered=np.all(self.C<=self.C[c],axis=1)
        # Truthful comparison chains give exact unit-coefficient certificates;
        # this also ensures a forced coverage question cannot get stuck being
        # asked again because of an LP coefficient rounding failure.
        edges={}
        for row in rows:
            a,b=(row['pa'],row['pb']) if row['plus'] else (row['pb'],row['pa'])
            edges.setdefault(a,[]).append(b)
        reachable={c};stack=[c]
        while stack:
            for p in edges.get(stack.pop(),[]):
                if p not in reachable:reachable.add(p);stack.append(p)
        self.covered[list(reachable)]=True
        V=np.array([(self.C[r['pa']]-self.C[r['pb']])*(1 if r['plus'] else -1) for r in rows]).reshape(-1,d)
        exact_V=[[(Fraction(float(self.C[r['pa'],j]))-Fraction(float(self.C[r['pb'],j])))
                   *(1 if r['plus'] else -1) for j in range(d)] for r in rows]
        scale=np.max(abs(V),axis=1) if len(V) else np.empty(0)
        folder=self.directory/f'clean{self.calls:03d}_q{len(rows)}';folder.mkdir(parents=True,exist_ok=False)
        proofs=[];lp_calls=0;forced=None
        for p in np.flatnonzero(~self.covered):
            p=int(p)
            if self.covered[p]:continue
            diff=self.C[c]-self.C[p]
            if not len(V):forced=p;break
            fit=linprog(np.r_[np.zeros(len(V)),-1.],
                A_ub=np.c_[(V/scale[:,None]).T,np.ones(d)],b_ub=diff,
                bounds=[(0,None)]*len(V)+[(None,None)],method='highs')
            lp_calls+=1;valid=False
            if fit.success:
                coefs=[Fraction(float(x)).limit_denominator(10**12)/Fraction(float(s))
                       for x,s in zip(fit.x[:-1],scale)]
                sums=[sum((a*v[j] for a,v in zip(coefs,exact_V)),Fraction(0)) for j in range(d)]
                exact_diff=[Fraction(float(self.C[c,j]))-Fraction(float(self.C[p,j])) for j in range(d)]
                valid=all(a>=0 for a in coefs) and all(a<=b for a,b in zip(sums,exact_diff))
                if valid:
                    caps=[Fraction(float(self.C[c,j]))-sums[j] for j in range(d)]
                    lower=[]
                    for cap in caps:
                        x=float(cap)
                        if Fraction(x)>cap:x=np.nextafter(x,-np.inf)
                        lower.append(x)
                    newly=np.all(self.C<=np.array(lower),axis=1)
                    assert newly[p]
                    self.covered|=newly
                    proofs.append(dict(point=p,lambda_=[str(a) for a in coefs],
                                       exact_coordinate_sums=[str(a) for a in sums],
                                       covered_count=int(newly.sum())))
            if not valid:
                forced=p;break
            if time.perf_counter()-begin>=3.5:break
        good=bool(np.all(self.covered))
        if good:self.certified_candidate=c
        else:
            if forced is None:forced=int(np.flatnonzero(~self.covered)[0])
            assert forced!=c
        event=dict(Q=len(rows),candidate=c,action='return' if good else 'continue',
            status='certified_clean' if good else 'clean_coverage_incomplete',
            seconds=time.perf_counter()-begin,covered=int(self.covered.sum()),
            candidates=n,LP_calls=lp_calls,proofs=proofs,
            exact_comparison_reachability=sorted(reachable),
            certificate_scope='Exact rational cone validation for stored float32 coordinates; all candidates covered',
            forced_pair=None if good else [c,forced])
        self.calls+=1;self.events.append(event);save(folder/'event.json',event)
        return dict(action=event['action'],audit=event,forced_pair=event['forced_pair'])
