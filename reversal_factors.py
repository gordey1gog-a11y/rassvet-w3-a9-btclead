"""Store each causal 1s profile once; reconstruct pivot and control rows by deterministic indexing."""
from collections import defaultdict
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

WINDOWS=(0,1,3,10,30)
def make(day,symbol,bars,leader_paths,turns,state,destination,settlements):
    # State is limited to complete earlier UTC days. A gap restarts rolling normalizations.
    if state.get("next")!=day:state.clear()
    idx=np.arange(day,day+86400,dtype=np.int64)
    def dense(f,col):
        return f.set_index("sec")[col].reindex(idx)
    c=dense(bars,"c").ffill()
    vol=dense(bars,"vol").fillna(0.)
    buy=dense(bars,"buy").fillna(0.)
    prev=state.get("prev_close",np.nan)
    f=pd.DataFrame(index=c.index)
    f["ret_1_bp"]=10000*(c/c.shift(1,fill_value=prev)-1)
    f["volume"]=vol
    f["taker_imbalance"]=(2*buy-vol)/vol.replace(0,np.nan)
    f["signed_flow"]=2*buy-vol
    f["utc_hour"]=(idx%86400)//3600
    rows=[(int(t),float(r)) for t,r in settlements if day*1000<=int(t)<(day+86400)*1000 and np.isfinite(r)]
    if "last_funding" in state:rows=[state["last_funding"]]+rows
    if rows:
        ts=np.array([t for t,r in rows],np.int64);rates=np.array([r for t,r in rows])
        pos=np.searchsorted(ts,idx*1000+999,side="right")-1;safe=np.maximum(pos,0)
        f["last_funding_bp"]=np.where(pos>=0,rates[safe]*10000,np.nan)
        f["time_since_funding_s"]=np.where(pos>=0,(idx*1000+999-ts[safe])/1000,np.nan)
        state["last_funding"]=rows[-1]
    for venue,leader in (("um","BTCUSDT"),("um","ETHUSDT")):
        path=leader_paths.get((venue,leader))
        file=path/(str(pd.Timestamp(day,unit="s").date())+".parquet") if path else None
        if file is None or not file.is_file():continue
        tape=c if leader==symbol else dense(pd.read_parquet(file,columns=["sec","c"]),"c").ffill()
        for w in (1,3,10,30):f[leader[:3].lower()+f"_move_{w}s_bp"]=10000*(tape/tape.shift(w)-1)
    history=state.get("ranges",[])
    date=pd.Timestamp(day,unit="s")
    utc=date.normalize()
    periods={"day":(utc-pd.Timedelta(days=1),utc),
             "week":(utc-pd.Timedelta(days=utc.weekday()+7),utc-pd.Timedelta(days=utc.weekday())),
             "month":(utc.to_period("M").start_time-pd.DateOffset(months=1),utc.to_period("M").start_time),
             "year":(pd.Timestamp(utc.year-1,1,1),pd.Timestamp(utc.year,1,1))}
    for tag,(start,end) in periods.items():
        lo=int(start.timestamp());hi=int(end.timestamp())
        available=[(h,l) for d,h,l in history if lo<=d<hi]
        if len(available)==(hi-lo)//86400:
            f[tag+"_high_dist_bp"]=10000*(c/max(v[0] for v in available)-1)
            f[tag+"_low_dist_bp"]=10000*(c/min(v[1] for v in available)-1)
    f["range_high_dist_bp"]=10000*(c/c.shift(1).rolling(60,min_periods=60).max()-1)
    f["range_low_dist_bp"]=10000*(c/c.shift(1).rolling(60,min_periods=60).min()-1)
    f["sweep_high_return"]=((dense(bars,"h")>c.shift(1).rolling(60).max())&(f.range_high_dist_bp<0)).astype(float)
    f["sweep_low_return"]=((dense(bars,"l")<c.shift(1).rolling(60).min())&(f.range_low_dist_bp>0)).astype(float)
    history=(history+[(day,float(bars.h.max()),float(bars.l.min()))])[-731:]
    state["ranges"]=history;state["next"]=day+86400;state["prev_close"]=float(c.iat[-1])
    moments=state.get("moments",[])
    old={};today={}
    for col in f.columns:
        v=f[col].to_numpy(dtype=float);finite=np.isfinite(v);x=v[finite]
        today[col]=(len(x),float(x.sum()),float(x@x))
        known=[m[col] for m in moments if col in m]
        if len(known)!=30:continue
        n,total,ss=np.sum(known,axis=0)
        if n>1 and ss>total*total/n:old[col]=(total/n,float(np.sqrt((ss-total*total/n)/(n-1))))
    state["moments"]=(moments+[today])[-30:]
    folder=destination/"features"/symbol;folder.mkdir(parents=True,exist_ok=True)
    tag=str(date.date())
    # Row index is the UTC-second offset. The IEEE float32 archive and daily normalizers reconstruct each feature window.
    fp=f.astype("float32");fp.to_parquet(folder/(tag+".parquet"),index=False,compression="zstd")
    import json
    (folder/(tag+".json")).write_text(json.dumps(dict(day=day,normalizers=old,control_seed_recipe="A9-20261203/{symbol}/{date}/{threshold}",offsets=WINDOWS)))
    if turns is None or turns.empty:return []
    results=[]
    for threshold,g in turns.groupby("threshold"):
        confirmation=(g.confirmation_ts.to_numpy(dtype=np.int64)//1000-day).astype(int)
        valid=confirmation[(confirmation>=0)&(confirmation<86400)]
        if not len(valid):continue
        ordinary=np.ones(86400,dtype=bool);ordinary[valid]=False
        extremes=g.pivot_ts.to_numpy(dtype=np.int64)//1000-day
        ordinary[extremes[(extremes>=0)&(extremes<86400)]]=False
        candidates=np.flatnonzero(ordinary&c.notna().to_numpy())
        if not len(candidates):continue
        seed=int.from_bytes(hashlib.sha256(f"A9-20261203/{symbol}/{tag}/{threshold}".encode()).digest()[:8],"big")
        draw=np.random.default_rng(seed).choice(candidates,5*len(valid),replace=5*len(valid)>len(candidates))
        for kind,events in (("turn",valid),("control",draw)):
            for offset in WINDOWS:
                points=events[events>=offset]-offset
                for col in f.columns:
                    val=f[col].to_numpy()[points];ok=np.isfinite(val)
                    available=int(ok.sum())
                    abnormal=0
                    if col in old:
                        mean,sd=old[col];abnormal=int((abs((val[ok]-mean)/sd)>=2).sum())
                    results.append((symbol,tag,threshold,kind,offset,col,len(events),available,
                                    available if col in old else 0,abnormal))
    return results

