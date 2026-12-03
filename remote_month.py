"""Sealed monthly bulk response and delayed execution checks on public aggTrades."""
import datetime as dt
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
from collections import defaultdict
import numpy as np
import pandas as pd
from numba import njit
from ingest import SEAL,convert
from measure import dense,eventset,exact_fill,response,xcorr
from cloud_pilot import get

ROOT=Path("market-work"); OUT=Path("research-output")
DAY=86400
def daynum(date):return int(pd.Timestamp(date,tz="UTC").timestamp())
def label(d):return str(pd.Timestamp(d,unit="s",tz="UTC").date())

def fetch_symbol(manifest,v,s,month):
    out=ROOT/"bars"/v/s
    for vv,ss,stamp,name in manifest:
        if (vv,ss,stamp[:7])!=(v,s,month):continue
        interval="monthly" if len(stamp)==7 else "daily"
        assert (len(stamp)==7 and stamp<"2025-11") or (len(stamp)==10 and stamp<="2025-11-14")
        if (out/("DONE_"+stamp)).exists():continue
        prefix="futures/um" if v=="um" else "spot"
        path=ROOT/name;get(f"https://data.binance.vision/data/{prefix}/{interval}/aggTrades/{s}/{name}",path)
        convert(v,s,stamp,path,ROOT/"bars")
        assert (out/("DONE_"+stamp)).is_file() and any(out.glob(stamp+"*.parquet"))
        path.unlink()
    return out

@njit(cache=True)
def pick(ix,side,entry,exit_,gross,basecost,funding,free):
    n=0;ss=0.;nn=0.;wins=0;gain=0.;loss=0.;ssq=0.;excluded=0
    for j in range(len(ix)):
        i=ix[j]
        if entry[i]<=free or exit_[i]<entry[i]:continue
        free=exit_[i]
        direction=side[j]
        totalcost=12.+2.+max(2.,direction*basecost[i])
        if not np.isfinite(funding[i]):
            excluded+=1;continue
        g=direction*gross[i];net=g-totalcost-direction*funding[i]
        n+=1;ss+=g;nn+=net;ssq+=net*net
        if net>0:wins+=1;gain+=net
        else:loss+=net
    return n,ss,nn,wins,gain,loss,ssq,excluded,free

def funding_tape(s,month):
    if month=="2025-11":
        path=Path("public_november.json")
        vals=json.loads(path.read_text()).get(s) if path.exists() else None
        return vals or []
    name=s+"-fundingRate-"+month+".zip";p=ROOT/name
    if not p.exists():get(f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{s}/{name}",p)
    frame=pd.read_csv(p)
    assert frame.calc_time.max()<=SEAL
    observations=list(zip(frame.calc_time.astype("int64").tolist(),frame.last_funding_rate.astype(float).tolist()))
    if "funding_interval_hours" in frame.columns:
        from settlement_calendar import missing_between
        observations.extend((ts,np.nan) for ts in missing_between(frame.calc_time,frame.funding_interval_hours))
    return sorted(observations)

def mark_tape(s,month,day):
    interval="daily" if month=="2025-11" else "monthly"
    date=label(day) if interval=="daily" else month
    assert date<="2025-11-14" and date!="2025-11"
    name=s+"-1m-"+date+".zip";p=ROOT/("mark-"+name)
    if not p.exists():get(f"https://data.binance.vision/data/futures/um/{interval}/markPriceKlines/{s}/1m/{name}",p)
    f=pd.read_csv(p,header=None,usecols=[0,1],names=["t","o"])
    f=f[pd.to_numeric(f.t,errors="coerce").notna()]
    ts=f.t.to_numpy(np.int64)
    assert ts.max()+59999<=SEAL
    return dict(zip(ts,f.o.to_numpy(float)))

def dense_day(path,day):
    pieces=[]
    for off in (-DAY,0,DAY):
        p=path/(label(day+off)+".parquet")
        if not p.exists():continue
        f=pd.read_parquet(p)
        if off<0:f=f.tail(121)
        if off>0:f=f.loc[f.sec<day+DAY+128]
        pieces.append(f)
    frame=pd.concat(pieces,ignore_index=True)
    end=day+DAY+(128 if (path/(label(day+DAY)+".parquet")).is_file() else 0)
    return frame,dense(frame,day-120,end)

def rewards(frame,symbol,day,settles,marks):
    sig=np.arange(day,day+DAY)
    t=frame.sec.to_numpy(np.int64)*1000+frame.first_ms.to_numpy(np.int64)
    allsets={}
    for delay in (1,2,5):
        row,et,ep,third,ref,valid=exact_fill(frame,sig,delay)
        adverse=(third/ref-1)*10000.
        for h in (1,4,16,64):
            j=np.searchsorted(t,(et//1000+h)*1000);ok=valid & (j<len(t));j=np.minimum(j,len(t)-1)
            exit_=np.where(ok,t[j],-1);px=frame.o.to_numpy()[j]
            if day+DAY==SEAL//1000+1:
                cut=valid & (np.searchsorted(t,(et//1000+h)*1000)>=len(t))
                exit_[cut]=int(frame.sec.iat[-1])*1000+int(frame.last_ms.iat[-1]);px[cut]=frame.c.iat[-1]
            carry=np.zeros(len(sig))
            for d in (day,day+DAY):
                through=(et<(d+DAY)*1000)&(exit_>=d*1000)
                if not through.any():continue
                rows=[(ts,rate) for ts,rate in settles if d*1000<=ts<(d+DAY)*1000]
                if not rows:carry[through]=np.nan
                for ts,rate in rows:
                    m=(et<ts)&(exit_>=ts)
                    if m.any():carry[m]+=rate*marks.get(ts//60000*60000,np.nan)/ep[m]*10000.
            allsets[delay,h]=(et,exit_,(px/ep-1)*10000,adverse,carry)
    return allsets

def compare(month,leader,s,follower,a):
    name=leader.parent.name+"_"+s+"_"+a
    rec=OUT/name;rec.mkdir(exist_ok=True,parents=True)
    dates=sorted({p.stem for p in leader.glob(month+"*.parquet")} & {p.stem for p in follower.glob(month+"*.parquet")})
    if not dates:return
    daylist=[daynum(date) for date in dates]
    try:settles=funding_tape(a,month)
    except Exception as exc:
        print("funding missing",a,month,type(exc).__name__,flush=True);settles=[]
    firstmarks={}
    # Precompute the signal tape once per date. Offsets and signs are reused on shifted-day controls.
    offsets={}; traces={}; corrs=[];curve_rows=[];hist=[];counts=[];ec=[]
    for date,day in zip(dates,daylist):
        l,lc=dense_day(leader,day);f,fc=dense_day(follower,day);L=min(len(lc),len(fc));lc=lc[:L];fc=fc[:L]
        ev=eventset(lc,day-120,day)
        fresh=np.zeros(L,dtype=bool);j=f.sec.to_numpy(np.int64)-day+120;j=j[(j>=0)&(j<L)];fresh[j]=True
        # The unconditional economics compares entries on every qualifying close.
        for w in (5,15,60):
            for r in (10,20,40,80):
                vv=[];ss=[];episodes=[]
                for sd in (-1,1):
                    ix,origin,edge,move=ev[w,r,sd]
                    ix=ix-120
                    vv.append(ix);ss.append(np.full(len(ix),sd,dtype=np.int8));episodes.append(edge.astype(bool))
                ix=np.concatenate(vv);side=np.concatenate(ss);cross=np.concatenate(episodes)
                order=np.argsort(ix,kind="stable")
                offsets[date,w,r]=(ix[order].astype("int32"),side[order],cross[order])
        # Return descriptive curves on distinct signed first crossings. Keep all-qualified count separately.
        selected={k:(ix[ed.astype(bool)],org[ed.astype(bool)],np.ones(np.count_nonzero(ed),dtype=bool),mov[ed.astype(bool)]) for k,(ix,org,ed,mov) in ev.items()}
        resp=response(lc,fc,day-120,day,selected,fresh)
        if not resp.empty:
            resp["utc_hour"]=(resp.signal_sec//3600)%24
            resp["already_followed"]=resp.already_bp>0
            resp["lag_bin"]=resp.first_lag_s.fillna(-1)
            resp["match_bin"]=resp.match_lag_s.fillna(-1)
            for x in ("lag_bin","match_bin"):
                tab=resp.groupby(["window","threshold",x],observed=True).size().reset_index(name="n")
                tab=tab.rename(columns={x:"seconds"});tab["type"]=x;tab["day"]=date;hist.append(tab)
            for key,by in [("day",[]),("hour",["utc_hour"]),("fresh",["fresh"]),("already",["already_followed"])]:
                group=resp.groupby(["window","threshold"]+by,observed=True)
                cols=["leader_bp","already_bp"]+["response_"+str(h) for h in (1,2,5,10,30,60)]+["remaining_"+str(h) for h in (1,2,5,10,30,60)]
                sums=group[cols].sum();sums.columns=["sum_"+x for x in cols]
                cnt=group[cols].count();cnt.columns=["n_"+x for x in cols]
                full=pd.concat([sums,cnt],axis=1).reset_index();full["stratum"]=key;full["day"]=date;curve_rows.append(full)
        cor=pd.DataFrame(xcorr(lc,fc,120,120+DAY),columns=["lag","n","xy","sx","sy","xx","yy"]);cor["day"]=date;corrs.append(cor)
        counts.append([date,len(l.query("sec>=@day and sec<@day+86400")),len(f.query("sec>=@day and sec<@day+86400"))])
    for outname,chunks in [("response",curve_rows),("lags",hist),("cor",corrs)]:
        if chunks:pd.concat(chunks,ignore_index=True).to_parquet(rec/(outname+".parquet"),index=False,compression="zstd")
    pd.DataFrame(counts,columns=["day","leader_observed_seconds","follower_observed_seconds"]).to_csv(rec/"coverage.csv",index=False)
    state={}
    for k,date in enumerate(dates):
        day=daylist[k];frame,fc=dense_day(follower,day)
        if month=="2025-11" or not firstmarks:
            try:firstmarks=mark_tape(a,month,day)
            except Exception:firstmarks={}
        rw=rewards(frame,a,day,settles,firstmarks)
        # Circular shifts by nonzero whole days within a contiguous observed segment, preserving UTC hour and fold.
        lo=hi=k
        while lo and daylist[lo]-daylist[lo-1]==DAY:lo-=1
        while hi+1<len(dates) and daylist[hi+1]-daylist[hi]==DAY:hi+=1
        for seed in range(21):
            source=k
            if seed:
                if hi==lo:continue
                rng=np.random.default_rng([20261203,seed,int(month.replace("-","")),sum(map(ord,a)),daylist[lo]//DAY])
                source=lo+(k-lo+int(rng.integers(1,hi-lo+1)))%(hi-lo+1)
            for w in (5,15,60):
                for r in (10,20,40,80):
                    ix,side,cross=offsets[dates[source],w,r]
                    if not len(ix):continue
                    for branch,mask in [(0,slice(None)),(1,cross)]:
                        ids=ix[mask];sd=side[mask]
                        if not len(ids):continue
                        for (delay,hold),arrays in rw.items():
                            key=(seed,w,r,branch,delay,hold)
                            stats=pick(ids,sd,*arrays,state.get(key,-1))
                            state[key]=stats[-1]
                            if stats[0] or stats[-2]:ec.append((date,seed,w,r,branch,delay,hold,*stats[:-1]))
        if (k+1)%5==0:print(name,date,"day-shift controls",flush=True)
    if ec:
        pd.DataFrame(ec,columns="day seed window threshold first_crossing delay hold n gross_sum net_sum wins gain loss sq excluded".split()).to_parquet(rec/"economics.parquet",index=False,compression="zstd")
    print("PAIR COMPLETE",month,name,len(dates),flush=True)

def main(month):
    assert "2020-01"<=month<="2025-11"
    ROOT.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    manifest=json.loads(Path("universe.json").read_text())
    available={(v,s) for v,s,d,n in manifest if d[:7]==month}
    leaders={}
    for v in ("um","spot"):
        for s in ("BTCUSDT","ETHUSDT"):
            if (v,s) in available:leaders[v,s]=fetch_symbol(manifest,v,s,month)
    for v,s in sorted(available,key=lambda key:(key[1]!="SOLUSDT",key[1]!="BTCUSDT",key[1],key[0])):
        path=leaders.get((v,s)) or fetch_symbol(manifest,v,s,month)
        if v=="um":
            for (lv,ls),lpath in leaders.items():
                if lv==v and s==ls:continue
                compare(month,lpath,ls,path,s)
        if s not in ("BTCUSDT","ETHUSDT") and ("um","BTCUSDT") in leaders:
            compare(month,path,s,leaders["um","BTCUSDT"],"BTCUSDT")
        if (v,s) not in leaders and path.is_dir() and list(path.glob("DONE_*")):
            shutil.rmtree(path)
        gc.collect()
if __name__=="__main__":main(sys.argv[1])

