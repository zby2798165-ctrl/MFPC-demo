import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def order_quantile(values,p):
    x=np.sort(np.asarray(values,float))
    if not len(x) or not 0<p<=1 or not np.isfinite(x).all():raise ValueError("invalid quantile")
    return float(x[int(np.ceil(len(x)*p))-1])

def peak_center(paths,alpha,start=181):
    paths=np.asarray(paths)
    if paths.ndim!=2 or paths.shape[1]<start:raise ValueError("incomplete paths")
    return order_quantile(paths[:,start-1:].max(1),1-alpha)

def amplitude(error,rho):
    if rho<=0:raise ValueError("rho must be positive")
    z=float(error/rho)
    # Stable logistic, attenuating in both tails.
    sig=1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
    return z*sig*(1-sig)

class SmallAR(nn.Module):
    """Trainable causal Gaussian AR surrogate; NOT Sundial/TimeFlow."""
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(10,24),nn.Tanh(),nn.Linear(24,2))
    def forward(self,features):
        out=self.net(features)
        delta=.05*torch.tanh(out[:,0])
        sigma=.005+.05*torch.sigmoid(out[:,1])
        return features[:,7]+delta,sigma

def features(history):
    return torch.cat([history[:,-8:],history.mean(1,keepdim=True),history.std(1,keepdim=True)],1)

def train_forecaster(series,cfg):
    x=torch.tensor(series);L=cfg["history"]
    h=torch.stack([x[t-L:t] for t in range(L,len(x))]);target=x[L:]
    feat=features(h);model=SmallAR();opt=torch.optim.Adam(model.parameters(),lr=cfg["learning_rate"]);logs=[]
    gen=torch.Generator().manual_seed(cfg["seed"])
    for step in range(cfg["train_steps"]):
        ids=torch.randint(len(feat),(128,),generator=gen)
        mu,sig=model(feat[ids]);loss=(sig.log()+.5*((target[ids]-mu)/sig)**2).mean()
        opt.zero_grad();loss.backward();opt.step();logs.append(float(loss.detach()))
    model.eval();model.requires_grad_(False)
    return model,logs

@torch.no_grad()
def sample_paths(model,history,cfg,seed):
    history=np.asarray(history,float)
    if len(history)!=cfg["history"] or not np.isfinite(history).all():raise ValueError("invalid causal context")
    K=cfg["paths"];H=cfg["horizon"];L=cfg["history"]
    buf=torch.zeros(K,L+H);buf[:,:L]=torch.tensor(history).float()[None]
    gen=torch.Generator().manual_seed(seed)
    for j in range(H):
        mu,sig=model(features(buf[:,j:j+L]))
        buf[:,L+j]=mu+sig*torch.randn(K,generator=gen)
    return buf[:,L:].numpy()

def calibration_centers(model,series,cfg):
    result=[]
    L,H,stride=cfg["history"],cfg["horizon"],cfg["stride"]
    for i,t in enumerate(range(L-1,len(series)-H,stride)):
        path=sample_paths(model,series[t-L+1:t+1],cfg,cfg["seed"]+10000+i)
        result.append({"index":i,"time":t,"b":peak_center(path,cfg["alpha"],cfg["target_start"]),
                       "y":float(np.max(series[t+cfg["target_start"]:t+H+1]))})
    return result

def initialize(records,lanes,alpha):
    states=[]
    for j in range(lanes):
        s=sorted(r["y"]-r["b"] for r in records if r["index"]%lanes==j)
        rank=int(np.ceil((len(s)+1)*(1-alpha)))
        if rank<1 or rank>len(s):raise ValueError(f"lane {j} insufficient calibration")
        states.append(float(s[rank-1]))
    return states

class MatureCalibrator:
    def __init__(self,states,cfg,delay=0,kind="ECI"):
        self.cfg=cfg;self.delay=delay;self.kind=kind
        self.D=int(np.ceil((cfg["horizon"]+delay)/cfg["stride"]))
        if len(states)!=self.D:raise ValueError("wrong lane count")
        self.q=list(states);self.version=[0]*self.D;self.pending=[];self.updates=[];self.expired=[]
    def issue(self,index,time,b):
        j=index%self.D
        rec={"index":index,"time":time,"lane":j,"b":float(b),"q":self.q[j],"U":float(b+self.q[j]),
             "version":self.version[j],"due":time+self.cfg["horizon"]+self.delay}
        self.pending.append(rec)
        return dict(rec)
    def advance(self,now,observed):
        if len(observed)!=now+1:raise ValueError("only observed prefix is permitted")
        due=[r for r in self.pending if r["due"]<=now]
        self.pending=[r for r in self.pending if r["due"]>now]
        for r in due:
            if now<r["time"]+self.cfg["horizon"]:raise AssertionError("immature label")
            future=np.asarray(observed[r["time"]+1:r["time"]+self.cfg["horizon"]+1])
            if len(future)!=self.cfg["horizon"] or not np.isfinite(future).all():
                self.expired.append(dict(r,reason="incomplete_future"));continue
            j=r["lane"]
            if self.version[j]!=r["version"]:raise RuntimeError("state-version violation")
            y=float(future[self.cfg["target_start"]-1:].max())
            err=y-r["U"];a=float(err>0);mag=amplitude(err,self.cfg["rho"]) if self.kind=="ECI" else 0.
            qnew=r["q"]+self.cfg["eta"]*(a-self.cfg["alpha"]+mag)
            self.q[j]=qnew;self.version[j]+=1
            self.updates.append(dict(r,arrival=now,y=y,error=err,binary=a,magnitude=mag,q_new=qnew))
    def identity_error(self):
        errors=[]
        for j in range(self.D):
            rows=[r for r in self.updates if r["lane"]==j]
            if rows:
                lhs=np.mean([r["binary"]-self.cfg["alpha"] for r in rows])
                rhs=(rows[-1]["q_new"]-rows[0]["q"])/(self.cfg["eta"]*len(rows))-np.mean([r["magnitude"] for r in rows])
                errors.append(abs(lhs-rhs))
        return max(errors,default=0.)

def replay(model,stream,calibration,cfg,delay=0,kind="ECI",cache=None):
    import time
    D=int(np.ceil((cfg["horizon"]+delay)/cfg["stride"]))
    state=MatureCalibrator(initialize(calibration,D,cfg["alpha"]),cfg,delay,kind)
    observed=[];outputs=[];events=[];cache={} if cache is None else cache
    L,H,stride=cfg["history"],cfg["horizon"],cfg["stride"]
    index=0;cooldown_end=-np.inf
    for now,value in enumerate(stream):
        observed.append(float(value))
        state.advance(now,observed)  # maturity before state read at this tick
        if now<L-1 or (now-(L-1))%stride:continue
        record={"index":index,"time":now,"available":False,"label_read":False}
        hist=np.asarray(observed[-L:])
        if np.isfinite(hist).all():
            begin=time.perf_counter()
            if now not in cache:
                paths=sample_paths(model,hist,cfg,cfg["seed"]+20000+index)
                center=peak_center(paths,cfg["alpha"],cfg["target_start"])
                cache[now]={"b":center,"generation_seconds":time.perf_counter()-begin}
            issued=state.issue(index,now,cache[now]["b"])
            latency=cache[now]["generation_seconds"]
            record.update(issued,available=True,delivery=now+latency,
                          timing_mode="shared_measured_generation_trace",
                          replay_compute_seconds=time.perf_counter()-begin)
            if issued["U"] >= cfg["threshold"] and record["delivery"] >= cooldown_end:
                events.append({"index":index,"issue":now,"delivery":record["delivery"]})
                cooldown_end=record["delivery"]+cfg["cooldown"]
        else:record["failure"]="incomplete_input"
        outputs.append(record);index+=1  # failed opportunities retain scheduled indices
    return outputs,events,state,cache

def evaluate(stream,outputs,alarms,cfg):
    """Offline reference-based event matching. No labels return to replay."""
    x=np.asarray(stream);L,H=cfg["history"],cfg["horizon"];tau=cfg["threshold"]
    eligible={r["index"]:r for r in outputs if r["time"]+H<len(x) and
              np.isfinite(x[r["time"]-L+1:r["time"]+H+1]).all()}
    # Contiguous observed threshold events; merge observed gaps of at most 60 s.
    active=np.isfinite(x)&(x>=tau);starts=np.flatnonzero(active&~np.r_[False,active[:-1]])
    ends=np.flatnonzero(active&~np.r_[active[1:],False]);intervals=[]
    for a,b in zip(starts,ends):
        if a==0 or b==len(x)-1 or not np.isfinite(x[max(0,a-1):min(len(x),b+2)]).all():continue
        if intervals and a-intervals[-1][1]-1<=60 and np.isfinite(x[intervals[-1][1]+1:a]).all():
            intervals[-1][1]=int(b)
        else:intervals.append([int(a),int(b)])
    onsets=[a for a,b in intervals if any(cfg["target_start"]<=a-r["time"]<=H for r in eligible.values())]
    used=set();leads=[]
    scored=[a for a in alarms if a["index"] in eligible]
    for onset in onsets:
        options=[(i,a) for i,a in enumerate(scored) if i not in used and
                 cfg["target_start"]<=onset-a["issue"]<=H and a["delivery"]<onset]
        if options:
            i,a=min(options,key=lambda ia:(ia[1]["delivery"],ia[1]["index"]));used.add(i);leads.append(onset-a["delivery"])
    valid=[r for r in eligible.values() if r["available"]]
    covered=[float(np.max(x[r["time"]+cfg["target_start"]:r["time"]+H+1])<=r["U"]) for r in valid]
    hours=len(eligible)*cfg["stride"]/3600
    return {"reference_opportunities":len(eligible),"observed_hours":hours,"eligible_events":len(onsets),
            "matched_events":len(leads),"event_recall":len(leads)/len(onsets) if onsets else None,
            "false_alarms_per_hour":(len(scored)-len(used))/hours if hours else None,
            "median_delivered_lead_seconds":float(np.median(leads)) if leads else None,
            "conditional_peak_coverage":float(np.mean(covered)) if covered else None,
            "served_and_covered":sum(covered)/len(eligible) if eligible else None}
