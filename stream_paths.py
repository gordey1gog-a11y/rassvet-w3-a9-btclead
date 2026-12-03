"""Stateful chronological structural-exit replay. A day boundary never closes a position."""
from collections import defaultdict
import numpy as np
import pandas as pd
from measure import dense,eventset,exact_fill
from tree_exits import make_tree,exits_for,replay_events
from ingest import SEAL

COLUMNS="exit_code signal_sec entry_ts exit_ts side entry_px exit_px gross_bp slippage_bp exit_reason mfe_bp mae_bp".split()
EXITS=["E1_25","E1_40","E1_60","E2","E3"]+[f"BE_{x}_{t}" for x in (16,20,30,50,100) for t in (30,50,100,200)]+["E4_1","E4_4","E4_16","E4_64"]

def opposite_after_entry(seconds,sides,entries):
    opposite=np.full(len(seconds),-1,np.int64)
    for sign in (-1,1):
        indexes=np.flatnonzero(sides==sign)
        other=seconds[sides==-sign]
        position=np.searchsorted(other*1000+999,entries[indexes],side="right")
        found=position<len(other)
        opposite[indexes[found]]=other[position[found]]
    return opposite

def initial():
    return {"next_day":None,"open":{},"free":{},"waiting":{},"prior_flow":None,"prior_leader":None,
            "first_follower":None,"gap_censored":0,"collisions":0,"seal_pending":0}

def outstanding(state):
    return {"structural_open":len(state["open"]), "fixed_open":len(state.get("fixed_open",{})),
            "delayed_signals":sum(len(rows) for rows in state["waiting"].values())}

def censor_gap(state):
    current=outstanding(state)
    counters={name:state.get(name,0) for name in ("collisions","seal_pending","unpriced_third")}
    counters.update({"gap_"+name:state.get("gap_"+name,0)+value for name,value in current.items()})
    counters["gap_censored"]=state.get("gap_censored",0)+current["structural_open"]+current["fixed_open"]
    state.clear()
    state.update(initial())
    state.update(counters)

def records_at(lc,base,day,context=None,config=None):
    ev=eventset(lc,base,day,config);out={}
    collision_count=0
    for w in (5,15,60):
        for r in (10,20,40,80):
            if config is not None and (w,r)!=config:continue
            parts=[]
            for side in (-1,1):
                ix,origin,edge,mv=ev[w,r,side]
                if len(ix):
                    parts.append(pd.DataFrame({"sec":ix+base,"side":np.int8(side),"origin":lc[origin],"onset":origin+base,"cross":edge.astype(bool),"move":mv}))
            if not parts:out[w,r]=np.empty((0,5));continue
            table=pd.concat(parts,ignore_index=True).sort_values(["sec","move"],ascending=[True,False])
            ties=table.sec.duplicated(keep=False);collision_count+=int(ties.sum()//2)
            # Structural primary is direction-unambiguous. Both signs remain in descriptive analysis.
            out[w,r]=table.loc[~ties,["sec","side","origin","cross","move"]].to_numpy(dtype=float)
            if context is not None:
                follower,available,profiles,only_cross=context
                keep=~ties & table.cross if only_cross else ~ties
                t=table.loc[keep,["sec","side","onset"]].to_numpy(np.int64)
                if len(t):
                    ix=t[:,0]-base;start=t[:,2]-base
                    signed=t[:,1]*(follower[ix]/follower[start]-1)*10000
                    for (sig,sd,_),fresh,value in zip(t,available[ix],signed):
                        profiles[w,r,int(sig),int(sd)]=(int(fresh),float(value))
    return out,collision_count

def step(day,lf,ff,nextff,state,branch="crossing",spot_strict=False,config=None,delays=(1,2,5)):
    """Yield outcomes from entries and carried states. Caller supplies complete adjacent raw days only."""
    from math import isfinite
    if state["next_day"] is not None and state["next_day"]!=day:
        censor_gap(state)
    if lf.empty or ff.empty:
        censor_gap(state)
        return
    base=day-121;end=day+86400
    prior=state["prior_leader"]
    # Preserve the last occupied leader print even if it is older than the warm-up interval.
    both=pd.concat([prior,lf],ignore_index=True) if prior is not None else lf
    lc=dense(both,base,end)
    fp=state.get("profile_follower")
    ff_history=pd.concat([fp,ff],ignore_index=True) if fp is not None else ff
    fc=dense(ff_history,base,end)
    available=np.zeros(len(fc),dtype=bool)
    observed=ff.sec.to_numpy(np.int64)-base
    available[observed]=True
    state["profile_follower"]=ff_history[["sec","c"]].tail(122).copy()
    profiles=state.setdefault("signal_profiles",{})
    signals,collision=records_at(lc,base,day,(fc,available,profiles,branch=="crossing"),config)
    state["collisions"]+=collision
    state["prior_leader"]=both.loc[both.sec<end].tail(122).copy()
    ft=ff.sec.to_numpy(np.int64)*1000+ff.first_ms.to_numpy(np.int64)
    op=ff.o.to_numpy(float);cl=ff.c.to_numpy(float)
    hi=make_tree(ff.h.to_numpy(float));neglo=make_tree(-ff.l.to_numpy(float))
    lu=make_tree(lc);ld=make_tree(-lc);lendes=len(lc)
    flux=2*ff.buy.to_numpy(float)-ff.vol.to_numpy(float)
    prev=state["prior_flow"];prevflux=np.r_[np.nan if prev is None else prev,flux[:-1]]
    flowup=np.flatnonzero((flux>0)&(prevflux<=0));flowdown=np.flatnonzero((flux<0)&(prevflux>=0))
    state["prior_flow"]=float(flux[-1])
    nextts=-1;nextpx=np.nan
    if nextff is not None and not nextff.empty:
        nextts=int(nextff.sec.iat[0])*1000+int(nextff.first_ms.iat[0]);nextpx=float(nextff.o.iat[0])
    seal=int(ff.sec.iat[-1])*1000+int(ff.last_ms.iat[-1]) if end*1000-1==SEAL else -1
    prevff=state["first_follower"]
    parts=[x for x in (prevff,ff,nextff) if x is not None and len(x)]
    fills=pd.concat(parts,ignore_index=True)
    atime=fills.sec.to_numpy(np.int64)*1000+fills.first_ms.to_numpy(np.int64)
    fixed_arrays=(atime,fills.o.to_numpy(float),fills.h.to_numpy(float),fills.l.to_numpy(float),fills.c.to_numpy(float),fills.last_ms.to_numpy(np.int64))
    state["first_follower"]=ff.tail(3).copy()
    sec_ff=ff.sec.to_numpy(np.int64)
    for (w,r),today in signals.items():
        if branch=="crossing" and len(today):today=today[today[:,3]>0]
        for delay in delays:
            key=w,r,delay
            free=state["free"].setdefault(key,np.full(25,-1,np.int64))
            fixed_free=state.setdefault("fixed_free",{}).setdefault(key,np.full(4,-1,np.int64))
            fixed_open=state.setdefault("fixed_open",{})
            wait=state["waiting"].get(key,np.empty((0,5)))
            allsig=np.concatenate([wait,today]) if len(wait) else today
            sec=allsig[:,0].astype(np.int64);sd=allsig[:,1].astype(np.int8);origin=allsig[:,2]
            # E2 observes matching-direction episodes on the new day even when a carried position opened earlier.
            out=[];still={}
            for h in range(4):
                prevpos=fixed_open.pop((key,h),None)
                if prevpos is None:continue
                osig,oe,oside,opx,osl,due,oldhi,oldlo=prevpos
                j=np.searchsorted(ft,due);xt=-1;xp=opx;reason=1
                if j<len(ft):xt=ft[j];xp=op[j]
                elif seal>=0:xt=seal;xp=cl[-1];reason=6
                highs=ff.h.to_numpy()[:j];lows=ff.l.to_numpy()[:j]
                excursion=[oldhi,oldlo,oside*(xp/opx-1)*10000]
                if j:excursion.extend([oside*(highs.max()/opx-1)*10000,oside*(lows.min()/opx-1)*10000])
                if xt>=0:
                    out.append((25+h,osig,oe,xt,oside,opx,xp,oside*(xp/opx-1)*10000,osl,reason,max(excursion),min(excursion)))
                    fixed_free[h]=xt
                else:fixed_open[key,h]=(osig,oe,oside,opx,osl,due,max(excursion),min(excursion))
            for k in range(25):
                pos=state["open"].pop((key,k),None)
                if pos is None:continue
                sig,et,side,ep,slip,level,mfe,mae=pos
                opposing=sec[(sd==-side)&(sec*1000+999>et)]
                opp=int(opposing[0]) if len(opposing) else -1
                tm,prices,reasons,newfav,newadv=exits_for(ft,op,cl,hi,neglo,lu,ld,base,lendes,
                    flowdown if side>0 else flowup,0,et,ep,side,level,opp,seal,mfe,mae,True,nextts,nextpx,1<<k)
                if tm[k]<0:
                    still[key,k]=(sig,et,side,ep,slip,level,float(newfav[k]),float(newadv[k]))
                    free[k]=np.iinfo(np.int64).max
                else:
                    gross=side*(prices[k]/ep-1)*10000
                    out.append((k,sig,et,tm[k],side,ep,prices[k],gross,slip,reasons[k],newfav[k],newadv[k]))
                    free[k]=tm[k]
            if len(sec):
                # The stricter spot branch admits the first future millisecond after the leader's entire closing bucket.
                if spot_strict:
                    target=sec+delay+1
                    ordrow=np.searchsorted(fills.sec.to_numpy(np.int64),target)
                    valid=ordrow<len(fills);ordrow=np.minimum(ordrow,len(fills)-1)
                    et=fills.sec.to_numpy(np.int64)[ordrow]*1000+fills.first_ms.to_numpy(np.int64)[ordrow]
                    ep=fills.o.to_numpy()[ordrow];third=fills.p3.to_numpy()[ordrow].copy()
                    counts=fills.n.to_numpy(np.int64);ends=np.cumsum(counts)
                    ordinal=ends[ordrow]-counts[ordrow]+4;other=np.searchsorted(ends,ordinal);ok=other<len(ends)
                    off=ordinal[ok]-(ends[other[ok]]-counts[other[ok]])-1
                    pm=fills[["p0","p1","p2","p3"]].to_numpy();third[ok]=pm[other[ok],off]
                    at=np.searchsorted(fills.sec.to_numpy(np.int64),target,side="left")-1
                    ref=fills.c.to_numpy()[np.maximum(at,0)];valid&=(at>=0)&np.isfinite(third)
                else:
                    ordrow,et,ep,third,ref,valid=exact_fill(fills,sec,delay)
                used=valid&(et>=day*1000)&(et<end*1000)
                eligibility=(sec+delay)*1000+(1000 if spot_strict else 999)
                unpriced=(~valid)&(et>=eligibility)&(et>=day*1000)&(et<end*1000)&~np.isfinite(third)
                state["unpriced_third"]=state.get("unpriced_third",0)+int(unpriced.sum())
                # Retain queued signals only when the earliest eligible fill lies after this UTC day.
                future=(valid&(et>=end*1000))|(~valid&((sec+delay)*1000+999>ft[-1]))
                state["waiting"][key]=allsig[future].copy() if seal<0 else np.empty((0,5))
                state["seal_pending"]+=int(future.sum()) if seal>=0 else 0
                ix=np.flatnonzero(used)
                if len(ix):
                    opposite=opposite_after_entry(sec,sd,et)
                    row=np.searchsorted(sec_ff,et[ix]//1000)
                    assert np.all(row<len(ft)) and (sec_ff[row]==et[ix]//1000).all()
                    sl=2+np.maximum(2.,sd[ix]*(third[ix]/ref[ix]-1)*10000)
                    from fixed_paths import evaluate as fixed_eval
                    fixed,unclosed=fixed_eval(sec[ix],sd[ix],ordrow[ix],et[ix],ep[ix],sl,*fixed_arrays,fixed_free,seal)
                    if len(fixed):out.extend(fixed)
                    for h,pending_fixed in enumerate(unclosed):
                        if pending_fixed[0]>=0:
                            j=int(pending_fixed[0]);i=ix[j]
                            fixed_open[key,h]=(int(sec[i]),int(et[i]),int(sd[i]),float(ep[i]),float(sl[j]),int(pending_fixed[1]),
                                             float(pending_fixed[2]),float(pending_fixed[3]))
                    completed,pending=replay_events(ft,op,cl,hi,neglo,lu,ld,base,lendes,flowup,flowdown,sec[ix],sd[ix],origin[ix],
                        opposite[ix],row,et[ix],ep[ix],sl,np.ones(len(ix),np.bool_),free,seal,nextts,nextpx)
                    for k,p in enumerate(pending):
                        if p[0]>=0:
                            j=int(p[0]);i=ix[j]
                            still[key,k]=(int(sec[i]),int(et[i]),int(sd[i]),float(ep[i]),float(sl[j]),float(origin[i]),float(p[1]),float(p[2]))
                    if len(completed):out.extend(completed)
            state["open"].update(still)
            if out:
                results=pd.DataFrame(out,columns=COLUMNS)
                results=results.astype({"exit_code":"int8","signal_sec":"int64","entry_ts":"int64","exit_ts":"int64","side":"int8","exit_reason":"int8"})
                assert (results.exit_ts>=results.entry_ts).all() and (results.entry_ts>=results.signal_sec*1000+999+delay*1000).all()
                assert int(results.exit_ts.max())<=SEAL
                results["window"]=np.int8(w);results["threshold"]=np.int8(r);results["delay"]=np.int8(delay)
                ids=2*results.signal_sec.to_numpy(np.int64)+(results.side.to_numpy()==1)
                unique,reverse=np.unique(ids,return_inverse=True)
                tags=np.array([profiles.get((w,r,int(i//2),int(2*(int(i)%2)-1)),(-1,np.nan)) for i in unique])[reverse]
                results["fresh_signal"]=tags[:,0].astype("int8");results["already_bp"]=tags[:,1].astype("float32")
                yield results
    alive=set()
    for book in (state["open"],state.get("fixed_open",{})):
        for ((w,r,delay),exit_id),pos in book.items():
            alive.add((w,r,int(pos[0]),int(pos[2])))
    for (w,r,delay),signals_next in state["waiting"].items():
        alive.update((w,r,int(row[0]),int(row[1])) for row in signals_next)
    state["signal_profiles"]={key:profiles[key] for key in alive if key in profiles}
    state["next_day"]=end

