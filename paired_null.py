"""Whole-day structural-exit placebo for one registered H7 cell and its identical 29-exit budget."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from stream_paths import EXITS,initial,step,censor_gap
from remote_month import daynum
from struct_remote import pack

def evaluate(month,ldir,fdir,ledger,out):
    labels=sorted({p.stem for p in ldir.glob(month+"*.parquet")}&{p.stem for p in fdir.glob(month+"*.parquet")})
    segments=[]
    for date in labels:
        if not segments or daynum(date)!=daynum(segments[-1][-1])+86400:segments.append([])
        segments[-1].append(date)
    segments=[seg for seg in segments if len(seg)>=2]
    if not segments:return
    stats=[]
    # Distinct offset draws when the observed segment has at least 21 dates.
    offsets=[]
    for seg in segments:
        options=np.arange(1,len(seg))
        rng=np.random.default_rng([20261203,daynum(seg[0])//86400,732])
        offsets.append(rng.choice(options,20,replace=len(options)<20))
    for seed in range(1,21):
        for matched_real in (False,True):
            for seg,jumps in zip(segments,offsets):
                state=initial();jump=int(jumps[seed-1])
                for i,date in enumerate(seg):
                    if i==len(seg)-jump:censor_gap(state)
                    shifted=(i+jump)%len(seg)
                    origin=seg[i if matched_real else shifted]
                    target=daynum(date)
                    lf=pd.read_parquet(ldir/(origin+".parquet"),columns=["sec","c"])
                    lf.sec=lf.sec.astype("int64")+target-daynum(origin)
                    ff=pd.read_parquet(fdir/(date+".parquet"))
                    preview=None
                    if i+1<len(seg) and i+1!=len(seg)-jump:
                        import pyarrow.parquet as pq
                        batch=next(pq.ParquetFile(fdir/(seg[i+1]+".parquet")).iter_batches(batch_size=8),None)
                        if batch is not None:preview=batch.to_pandas()
                    results=list(step(target,lf,ff,preview,state,config=(15,20),delays=(2,)))
                    if not results:continue
                    tab=pack(pd.concat(results,ignore_index=True));ledger.attach("ETHUSDT",tab)
                    for k,exit_id in enumerate(EXITS):
                        g=tab[(tab.exit_mask.to_numpy() & np.uint32(1<<k))!=0]
                        f=g[np.isfinite(g.net_bp)&np.isfinite(g.gross_bp)]
                        stats.append((seed,matched_real,date,jump,exit_id,len(g),len(f),f.gross_bp.sum(),f.net_bp.sum(),(f.net_bp>0).sum()))
            print("STRUCTURAL NULL",month,seed,matched_real,flush=True)
    table=pd.DataFrame(stats,columns="seed matched_real day shifted_days exit_id fills n gross_sum net_sum wins".split())
    folder=out/"null";folder.mkdir(exist_ok=True)
    table.to_parquet(folder/"BTC_ETH_20bp_15s_D2.parquet",index=False,compression="zstd")
    summary=table.groupby(["seed","matched_real","exit_id"],as_index=False)[["n","gross_sum","net_sum"]].sum()
    summary["net_bp"]=summary.net_sum/summary.n.replace(0,np.nan);summary["gross_bp"]=summary.gross_sum/summary.n.replace(0,np.nan)
    counts=summary.groupby(["seed","matched_real"]).net_bp.agg(lambda x:int((x>0).sum())).unstack()
    status=dict(month=month,threshold_bp=20,window_s=15,delay_s=2,exits=29,seeds=len(counts),
        null_p95_positive_exit_count=float(counts[False].quantile(.95)),
        real_positive_exit_count_range=[int(counts[True].min()),int(counts[True].max())],
        unique_offsets_by_segment=[len(set(x)) for x in offsets],positive_count_is_descriptive=True,
        eligible_walkforward_training=False)
    (folder/"BTC_ETH_20bp_15s_D2.json").write_text(json.dumps(status))

