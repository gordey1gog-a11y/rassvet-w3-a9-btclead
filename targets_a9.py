"""Directional changes are retrospective labels. This module has no path into event detection."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from ingest import SEAL
@njit(cache=True)
def advance(ts,close,spacing,state):
    # State stores extreme timestamp, price and the threshold known at that extreme.
    trend,h_ts,h_px,h_dist,l_ts,l_px,l_dist=state
    out=np.empty((len(ts),5));n=0
    for i in range(len(ts)):
        x=close[i];t=ts[i];dist=spacing[i]
        if not np.isfinite(x):continue
        if not np.isfinite(h_px):
            if not np.isfinite(dist) or dist<=0:continue
            h_ts=l_ts=t;h_px=l_px=x;h_dist=l_dist=dist
        if trend>=0 and x>h_px:h_ts=t;h_px=x;h_dist=dist
        if trend<=0 and x<l_px:l_ts=t;l_px=x;l_dist=dist
        if trend>=0 and h_dist>0 and h_px-x>=h_dist:
            out[n,0]=h_ts;out[n,1]=t;out[n,2]=h_px;out[n,3]=-1;out[n,4]=h_dist;n+=1
            trend=-1;l_ts=t;l_px=x;l_dist=dist
        elif trend<=0 and l_dist>0 and x-l_px>=l_dist:
            out[n,0]=l_ts;out[n,1]=t;out[n,2]=l_px;out[n,3]=1;out[n,4]=l_dist;n+=1
            trend=1;h_ts=t;h_px=x;h_dist=dist
    return out[:n].copy(),np.array([trend,h_ts,h_px,h_dist,l_ts,l_px,l_dist])
def label_day(frame,day,state):
    if state.get("next_day")!=day:state.clear()
    d=frame.set_index("sec")[["h","l","c"]].reindex(np.arange(day,day+86400))
    if len(d) and pd.isna(d.c.iat[0]) and "prev_close" in state:d.iloc[0]=state["prev_close"]
    d.c=d.c.ffill();d.h=d.h.fillna(d.c);d.l=d.l.fillna(d.c)
    cl=d.c.to_numpy();prior=np.r_[state.get("prev_close",np.nan),cl[:-1]]
    tr=np.maximum(d.h.to_numpy()-d.l.to_numpy(),np.maximum(abs(d.h.to_numpy()-prior),abs(d.l.to_numpy()-prior)))
    prep=np.r_[state.get("tr_tail",np.empty(0)),tr];atr=pd.Series(prep).rolling(14,min_periods=14).mean().to_numpy()[-len(d):]
    state["tr_tail"]=prep[-13:].copy();state["prev_close"]=float(cl[-1]);state["next_day"]=day+86400
    ts=d.index.to_numpy(np.int64)*1000+999
    assert ts[-1]<=SEAL
    items=[]
    for kind,levels in [("bp",(30,60,100,200,400)),("ATR14",(1,2,3,5))]:
        for level in levels:
            th=f"{level}{kind}";values=cl*(level/10000) if kind=="bp" else atr*level
            old=state.get(th,np.array([0.,0.,np.nan,np.nan,0.,np.nan,np.nan]))
            found,state[th]=advance(ts,cl,values,old)
            if not len(found):continue
            tab=pd.DataFrame(found,columns="pivot_ts confirmation_ts pivot_px outgoing_side distance".split())
            tab=tab.astype({"pivot_ts":"int64","confirmation_ts":"int64","outgoing_side":"int8"})
            tab["threshold"]=th;tab["segment"]=state.setdefault("segment",day);items.append(tab)
    return pd.concat(items,ignore_index=True) if items else None

