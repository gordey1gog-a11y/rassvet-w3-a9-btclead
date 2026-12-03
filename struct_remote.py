"""Stateful structural-exit jobs replay a follower group chronologically across all admitted months."""
from collections import defaultdict
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ingest import SEAL,convert
from remote_month import fetch_symbol,funding_tape,mark_tape,ROOT,label,daynum
from cloud_pilot import get
from stream_paths import initial,step
from test_paths_a9 import check
OUT=Path("struct-output")

def pack(df):
    df=df.copy()
    df["signal_ts"]=df.signal_sec.astype("int64")*1000+999
    df["mask"]=np.left_shift(np.uint32(1),df.exit_code.to_numpy(np.uint32))
    key=[c for c in df.columns if c not in ("mask","exit_code","signal_sec")]
    out=df.groupby(key,sort=False,dropna=False).agg(exit_mask=("mask","sum")).reset_index()
    out["exit_mask"]=out.exit_mask.astype("uint32")
    assert sum(int(x).bit_count() for x in out.exit_mask)==len(df)
    return out

class Funding:
    def __init__(self):
        self.by_month={};self.by_day={};self.marks={}
    def add(self,s,date):
        if (s,date) in self.by_day:return
        m=date[:7];day=daynum(date)
        if (s,m) not in self.by_month:
            try:self.by_month[s,m]=funding_tape(s,m)
            except Exception:self.by_month[s,m]=[]
        tag=date if m=="2025-11" else m
        if (s,tag) not in self.marks:
            try:self.marks[s,tag]=mark_tape(s,m,day)
            except Exception:self.marks[s,tag]={}
        marks=self.marks[s,tag]
        self.by_day[s,date]=[(int(t),r,marks.get(int(t)//60000*60000,np.nan)) for t,r in self.by_month[s,m] if day*1000<=int(t)<(day+86400)*1000]
    def attach(self,s,df):
        e=df.entry_ts.to_numpy(np.int64);x=df.exit_ts.to_numpy(np.int64);start=int(e.min())//86400000
        last=int(x.max())//86400000;unknown=np.zeros(last-start+1,dtype=np.int32);ts=[];cash=[];bad=[]
        for i,k in enumerate(range(start,last+1)):
            day=label(k*86400);self.add(s,day);rows=self.by_day[s,day]
            if not rows:unknown[i]=1;continue
            for t,r,m in rows:
                ts.append(t);bad.append(not np.isfinite(r) or not np.isfinite(m) and r!=0)
                cash.append(r*m if np.isfinite(r) and np.isfinite(m) else 0.)
        prefix=np.r_[0,np.cumsum(unknown)]
        miss=prefix[x//86400000-start+1]>prefix[e//86400000-start]
        ts=np.array(ts,np.int64);lo=np.searchsorted(ts,e,side="right");hi=np.searchsorted(ts,x,side="right")
        u=np.r_[0,np.cumsum(bad,dtype=np.int64)];c=np.r_[0.,np.cumsum(cash)]
        miss|=u[hi]>u[lo]
        if len(ts):
            last=ts[np.maximum(hi-1,0)];miss|=(hi>lo)&(last//1000==x//1000)&(x%1000==999)&df.exit_reason.isin([2,3]).to_numpy()
        funding=df.side.to_numpy(np.float64)*10000.0*(c[hi]-c[lo])/df.entry_px.to_numpy()
        funding[miss]=np.nan
        df["funding_bp"]=funding;df["fees_bp"]=np.float32(12)
        df["net_bp"]=df.gross_bp-df.fees_bp-df.slippage_bp-funding
        df["funding_settlements"]=(hi-lo).astype("int16");df["uncertain_funding"]=miss
        df["seal_clipped"]=df.exit_reason.eq(6)

def main(group,only_month=None,carry=None):
    assert group.endswith("USDT") and group.isalnum()
    ROOT.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    (OUT/"tree_tests.json").write_text(json.dumps(check()))
    source=Path("ready-universe.json")
    manifest=json.loads((source if source.is_file() else Path("universe.json")).read_text())
    months=sorted({d[:7] for v,s,d,n in manifest if s==group})
    calendars=defaultdict(set)
    for v,s,d,n in manifest:calendars[d[:7]].add((v,s))
    positions={};ledger=Funding();coverage=[];target_state={}
    if carry is not None:
        positions,target_state=carry
    for m in months:
        if only_month is not None and m!=only_month:continue
        have=calendars[m];requested=[]
        if ("um",group) in have:
            for v in ("um","spot"):
                for leader in ("BTCUSDT","ETHUSDT"):
                    if (v,leader) in have and (v,leader)!=("um",group):requested.append((v,leader,group))
        if group not in ("BTCUSDT","ETHUSDT") and ("um","BTCUSDT") in have:
            requested.extend((v,group,"BTCUSDT") for v in ("um","spot") if (v,group) in have)
        paths={}
        for v,s,a in requested:
            for key in [(v,s),("um",a)]:
                if key not in paths:paths[key]=fetch_symbol(manifest,key[0],key[1],m)
        if not paths:continue
        if ("um",group) in paths:
            from targets_a9 import label_day
            from reversal_factors import make
            explain=[]
            labels=OUT/"labels"/group;labels.mkdir(parents=True,exist_ok=True)
            for f in sorted(paths["um",group].glob(m+"*.parquet")):
                bars=pd.read_parquet(f,columns=["sec","h","l","c","vol","buy"])
                targets=label_day(bars,daynum(f.stem),target_state)
                if targets is not None:targets.to_parquet(labels/f.name,index=False,compression="zstd")
                ledger.add(group,f.stem)
                explain.extend(make(daynum(f.stem),group,bars,paths,targets,target_state.setdefault("profiles",{}),OUT,
                    ledger.by_month.get((group,m),[])))
            if explain:
                explain_dir=OUT/"explain"/group;explain_dir.mkdir(parents=True,exist_ok=True)
                data=pd.DataFrame(explain,columns="symbol day threshold sample offset_s factor sampled available measured abnormal".split())
                data.to_parquet(explain_dir/(m+".parquet"),index=False,compression="zstd")
        for v,s,a in requested:
            pair=v+"_"+s+"_"+a;out=OUT/pair/m;out.mkdir(parents=True,exist_ok=True)
            st=positions.setdefault(pair,initial());ldir=paths[v,s];fdir=paths["um",a]
            dates=sorted({p.stem for p in ldir.glob(m+"*.parquet")}&{p.stem for p in fdir.glob(m+"*.parquet")})
            for date in dates:
                day=daynum(date);nxt=label(day+86400);fp=fdir/(nxt+".parquet")
                if not fp.exists() and nxt[:7]!=m and nxt[:7] in calendars and ("um",a) in calendars[nxt[:7]] and (v,s) in calendars[nxt[:7]]:
                    fp=ROOT/"edge"/"um"/a/(nxt+".parquet")
                    if not fp.exists():
                        name=f"{a}-aggTrades-{nxt}.zip";raw=ROOT/name
                        try:
                            get(f"https://data.binance.vision/data/futures/um/daily/aggTrades/{a}/{name}",raw)
                            convert("um",a,nxt,raw,ROOT/"edge");raw.unlink()
                        except Exception as exc:print("boundary unavailable",pair,nxt,type(exc).__name__,flush=True)
                nf=None
                if fp.exists():
                    import pyarrow.parquet as pq
                    batch=next(pq.ParquetFile(fp).iter_batches(batch_size=8),None)
                    if batch is not None:nf=batch.to_pandas()
                lf=pd.read_parquet(ldir/(date+".parquet"));ff=pd.read_parquet(fdir/(date+".parquet"))
                # The primary trigger is frozen for the chronological coverage pass.
                # The independent fixed-holding sweep retains the complete trigger grid.
                scope=(15,20) if only_month is not None else None
                chunks=list(step(day,lf,ff,nf,st,spot_strict=v=="spot",config=scope));n=sum(len(x) for x in chunks)
                if n:
                    df=pack(pd.concat(chunks,ignore_index=True));ledger.attach(a,df)
                    df.to_parquet(out/(date+".parquet"),index=False,compression="zstd")
                from stream_paths import outstanding
                coverage.append(dict(pair=pair,day=date,completed_trades=n,trigger_scope="20bp_in_15s" if scope else "full_grid",**outstanding(st),
                    ambiguous_seconds=st["collisions"],seal_pending_entries=st["seal_pending"],
                    first_entry_missing_third=st.get("unpriced_third",0),
                    **{k:v for k,v in st.items() if k.startswith("gap_")}))
            print("STRUCT",pair,m,"days",len(dates),"open",len(st["open"]),flush=True)
            if only_month is not None:
                from discovery_tape import write_month
                write_month(pair,m,ldir,fdir,dates,ledger,OUT)
            if only_month=="2020-01" and pair=="um_BTCUSDT_ETHUSDT":
                try:
                    from paired_null import evaluate
                    evaluate(m,ldir,fdir,ledger,OUT)
                except Exception as exc:
                    import traceback
                    folder=OUT/"null";folder.mkdir(exist_ok=True)
                    (folder/"issue.json").write_text(json.dumps({"month":m,"pair":pair,"error":str(exc),"trace":traceback.format_exc()}))
                    print("STRUCTURAL NULL INCOMPLETE",pair,m,type(exc).__name__,flush=True)
        for key,path in paths.items():
            if only_month is not None and key[1] in ("BTCUSDT","ETHUSDT"):continue
            for file in path.glob(m+"*.parquet"):file.unlink()
        ledger.marks.clear();gc.collect()
        pd.DataFrame(coverage).to_csv(OUT/"coverage.csv",index=False)
    from stream_paths import outstanding
    (OUT/"unresolved.json").write_text(json.dumps({pair:dict(next_day=st["next_day"],**outstanding(st),
        **{k:v for k,v in st.items() if k.startswith("gap_")}) for pair,st in positions.items()}))
    return positions,target_state,coverage
if __name__=="__main__":
    import sys
    main(sys.argv[1])

