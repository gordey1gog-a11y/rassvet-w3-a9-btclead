"""Descriptive event response and exact delayed execution primitives."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import correlate
from ingest import SEAL

WINDOWS=(5,15,60)
LEVELS=(10,20,40,80)
HORIZONS=(1,2,5,10,30,60)
DAY=86400

def dense(frame, base, stop):
    """Last observed price at every second close, never a backfilled price."""
    sec=frame.sec.to_numpy(np.int64)
    assert np.all(np.diff(sec)>0) and sec[-1]*1000+999<=SEAL
    axis=np.arange(base,stop,dtype=np.int64)
    index=np.searchsorted(sec,axis,side="right")-1
    close=frame.c.to_numpy()[np.maximum(index,0)].copy()
    close[index<0]=np.nan
    return close

def eventset(price,base,day,config=None):
    ar=pd.Series(price)
    index=np.arange(len(ar))
    result={}
    for window in WINDOWS:
        if config is not None and window!=config[0]:continue
        past=ar.shift()
        for side,extreme in [(1,past.rolling(window).min()),(-1,past.rolling(window).max())]:
            variation=side*(ar.to_numpy()/extreme.to_numpy()-1)*10000.
            for level in LEVELS:
                if config is not None and level!=config[1]:continue
                active=variation>=level
                allix=np.flatnonzero(active & (index+base>=day) & (index+base<day+DAY))
                if not len(allix):
                    result[(window,level,side)]=(allix,allix,allix,np.empty(0))
                    continue
                onset=~active[np.maximum(allix-1,0)]
                # Most recent occurrence of the extremum if prices tie.
                history=price[allix[:,None]-np.arange(1,window+1)]
                offset=(np.argmin(history,axis=1) if side==1 else np.argmax(history,axis=1))+1
                result[(window,level,side)]=(allix,allix-offset,onset,variation[allix])
    return result

def xcorr(lead,follow,daystart,dayend):
    a=np.diff(np.log(lead))*10000
    b=np.diff(np.log(follow))*10000
    src=a[daystart-1:dayend-1]
    out=[]
    # Restrict both response timestamps to covered intervals and use pairwise Pearson.
    x=src.copy()
    y=b[daystart-1:dayend-1].copy()
    mx=np.isfinite(x).astype(float); my=np.isfinite(y).astype(float)
    x=np.nan_to_num(x); y=np.nan_to_num(y)
    def corr(left,right):
        full=correlate(left,right,mode="full",method="fft")
        return full[len(x)-61:len(x)+60]
    n=np.rint(corr(my,mx)).astype(int)
    for lag,nn,xy,sx,sy,xx,yy in zip(range(-60,61),n,corr(y,x),corr(my,x),corr(y,mx),corr(my,x*x),corr(y*y,mx)):
        out.append((lag,nn,xy,sx,sy,xx,yy))
    return out

def response(lead,follow,base,day,events,present):
    allrows=[]
    for (w,r,side),(ix,origin,edge,move) in events.items():
        if not len(ix): continue
        take=np.isfinite(follow[ix]) & np.isfinite(follow[origin])
        ix,origin,edge,move=(arr[take] for arr in (ix,origin,edge,move))
        if not len(ix):continue
        start=follow[origin]
        signed_at=side*(follow[ix]/start-1)*10000
        # First same-direction post-event response / full leader magnitude. Right censor at 60s.
        first=np.full(len(ix),np.nan); catch=np.full(len(ix),np.nan)
        for t in range(1,61):
            valid=(ix+t)<len(follow)
            px=np.full(len(ix),np.nan);px[valid]=follow[ix[valid]+t]
            diff=side*(px/follow[ix]-1)*10000
            first[np.isnan(first)&(diff>0)]=t
            catch[np.isnan(catch)&(side*(px/start-1)*10000>=move)]=t
        catch[signed_at>=move]=0
        data={"signal_sec":(ix+base).astype("int32"),"origin_sec":(origin+base).astype("int32"),
              "window":np.int8(w),"threshold":np.int8(r),"side":np.int8(side),"crossing":edge,
              "leader_bp":move.astype("float32"),"already_bp":signed_at.astype("float32"),
              "fresh":present[ix],"first_lag_s":first.astype("float32"),"match_lag_s":catch.astype("float32")}
        for h in HORIZONS:
            j=ix+h
            ahead=np.full(len(ix),np.nan); v=j<len(follow);ahead[v]=follow[j[v]]
            data["response_"+str(h)]=(side*(ahead/start-1)*10000/move).astype("float32")
            data["remaining_"+str(h)]=(side*(ahead/follow[ix]-1)*10000).astype("float32")
        allrows.append(pd.DataFrame(data))
    return pd.concat(allrows,ignore_index=True) if allrows else pd.DataFrame()

def exact_fill(frame,signals,delay):
    """Return actual eligible trade and price of individual trade +3 (including boundary ties)."""
    sec=frame.sec.to_numpy(np.int64)
    target=signals+delay
    edgepos=np.searchsorted(sec,target)
    safe=np.minimum(edgepos,len(sec)-1)
    e0=frame.e0.to_numpy()
    edge=(edgepos<len(sec))&(sec[safe]==target)&np.isfinite(e0[safe])
    regular=np.searchsorted(sec,target,side="right")
    row=np.where(edge,edgepos,regular)
    valid=row<len(sec)
    row=np.minimum(row,len(sec)-1)
    firstpx=np.where(edge,e0[row],frame.o.to_numpy()[row])
    times=sec[row]*1000+np.where(edge,999,frame.first_ms.to_numpy()[row])
    tag=np.zeros(len(row),dtype=int)
    third=np.full(len(row),np.nan)
    for k in range(4):
        value=np.where(edge,frame["e"+str(k)].to_numpy()[row],frame["p"+str(k)].to_numpy()[row])
        tag+=np.isfinite(value)
        if k==3: third=value.copy()
    unresolved=np.flatnonzero(valid & ~np.isfinite(third))
    # Most seconds have >=4 constituent prints; sparse followers can span successive seconds.
    pmat=frame[["p0","p1","p2","p3"]].to_numpy(copy=False)
    if len(unresolved):
        counts=frame.n.to_numpy(np.int64)
        ends=np.cumsum(counts)
        ordinal=ends[row[unresolved]]+4-tag[unresolved]
        j=np.searchsorted(ends,ordinal)
        good=j<len(ends)
        offs=ordinal[good]-(ends[j[good]]-counts[j[good]])-1
        assert np.all((offs>=0)&(offs<4))
        third[unresolved[good]]=pmat[j[good],offs]
    refrow=np.searchsorted(sec,target,side="right")-1
    ref=np.where(edge,firstpx,frame.c.to_numpy()[np.maximum(refrow,0)])
    valid &= (refrow>=0)&np.isfinite(third)
    assert np.all(times[valid]>=(signals[valid]+delay)*1000+999)
    return row,times,firstpx,third,ref,valid

