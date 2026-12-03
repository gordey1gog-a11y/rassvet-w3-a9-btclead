"""Event-level decision features and matched outcomes for fixed quarterly discovery tests."""
from pathlib import Path
import numpy as np
import pandas as pd
from measure import dense,eventset,exact_fill
from ingest import SEAL
from remote_month import label,daynum

def signal_table(path,date):
    day=daynum(date)
    pieces=[]
    prev=path/(label(day-86400)+".parquet")
    if prev.is_file():pieces.append(pd.read_parquet(prev,columns=["sec","c"]).tail(121))
    pieces.append(pd.read_parquet(path/(date+".parquet"),columns=["sec","c"]))
    leader=dense(pd.concat(pieces,ignore_index=True),day-120,day+86400)
    ev=eventset(leader,day-120,day,(15,20))
    rows=[]
    for side in (-1,1):
        ids,start,cross,move=ev[15,20,side];use=cross.astype(bool)
        rows.extend(zip(ids[use]-120,start[use]-120,np.full(use.sum(),side),move[use]))
    table=pd.DataFrame(rows,columns=["offset","onset","side","leader_bp"])
    return table.loc[~table.offset.duplicated(keep=False)].sort_values("offset")

def write_month(pair,month,leader,follower,dates,ledger,dest):
    if pair not in ("um_BTCUSDT_SOLUSDT","um_ETHUSDT_SOLUSDT","um_BTCUSDT_ETHUSDT") or not dates:return
    cache={d:signal_table(leader,d) for d in dates}
    out=dest/"discovery"/pair;out.mkdir(parents=True,exist_ok=True)
    s=pair.split("_")[-1]
    result=[]
    for i,date in enumerate(dates):
        day=daynum(date)
        pieces=[];before=follower/(label(day-86400)+".parquet");after=follower/(label(day+86400)+".parquet")
        if before.is_file():pieces.append(pd.read_parquet(before).tail(121))
        own=pd.read_parquet(follower/(date+".parquet"));pieces.append(own)
        if after.is_file():pieces.append(pd.read_parquet(after).iloc[:150])
        ff=pd.concat(pieces,ignore_index=True)
        fc=dense(ff,day-120,day+86400)
        occupied=ff.sec.to_numpy(np.int64)
        at=occupied*1000+ff.first_ms.to_numpy(np.int64)
        left=right=i
        while left and daynum(dates[left])-daynum(dates[left-1])==86400:left-=1
        while right+1<len(dates) and daynum(dates[right+1])-daynum(dates[right])==86400:right+=1
        for seed in range(21):
            source=i
            if seed:
                if right==left:continue
                rng=np.random.default_rng([20261203,seed,int(month.replace("-","")),sum(map(ord,s)),daynum(dates[left])//86400])
                source=left+(i-left+int(rng.integers(1,right-left+1)))%(right-left+1)
            events=cache[dates[source]]
            if events.empty:continue
            sig=events.offset.to_numpy(np.int64)+day
            side=events.side.to_numpy(np.int64)
            ix=sig-day+120;origin=events.onset.to_numpy(np.int64)+120
            signed=side*(fc[ix]/fc[origin]-1)*10000.
            follower10=side*(fc[ix]/fc[ix-10]-1)*10000.
            last=np.searchsorted(occupied,sig,side="right")-1
            age=np.where(last>=0,sig-occupied[np.maximum(last,0)],np.nan)
            row,et,ep,third,ref,valid=exact_fill(ff,sig,2)
            j=np.searchsorted(at,(et//1000+16)*1000)
            ok=valid&(j<len(at));safe=np.minimum(j,len(at)-1)
            xt=at[safe].copy();xp=ff.o.to_numpy()[safe].copy()
            seal_day=(day+86400)*1000-1==SEAL
            clipped=valid&(j>=len(at))&seal_day
            if clipped.any():xt[clipped]=int(own.sec.iat[-1])*1000+int(own.last_ms.iat[-1]);xp[clipped]=own.c.iat[-1];ok|=clipped
            tab=pd.DataFrame(dict(seed=seed,pair=pair,day=date,signal_ts=sig*1000+999,entry_ts=et,entry_px=ep,exit_ts=xt,
                exit_px=xp,side=side,leader_bp=events.leader_bp.to_numpy(float),already_bp=signed,follower_10s_bp=follower10,
                age_s=age,utc_hour=(sig%86400)//3600,gross_bp=side*(xp/ep-1)*10000.,slippage_bp=2+np.maximum(2.,side*(third/ref-1)*10000.),
                exit_reason=np.where(clipped,6,1),priced=ok))
            accepted=tab.loc[ok].copy()
            if len(accepted):
                ledger.attach(s,accepted)
                for col in ("fees_bp","funding_bp","net_bp"):tab.loc[accepted.index,col]=accepted[col]
            for col in ("gross_bp","slippage_bp","fees_bp","funding_bp","net_bp"):
                if col not in tab:tab[col]=np.nan
                tab.loc[~ok,col]=np.nan
            tab.loc[~ok,["entry_ts","exit_ts"]]=-1
            result.append(tab)
        if len(result)>120:
            pd.concat(result,ignore_index=True).to_parquet(out/(date+".parquet"),index=False,compression="zstd");result=[]
    if result:pd.concat(result,ignore_index=True).to_parquet(out/(dates[-1]+"_tail.parquet"),index=False,compression="zstd")

