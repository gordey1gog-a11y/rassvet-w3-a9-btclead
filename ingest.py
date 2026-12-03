"""Build event-time-preserving sparse seconds from sealed public aggTrades."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
WAVE = HERE.parent
RAW = Path(os.environ.get("A9_RAW", "./raw"))
CACHE = HERE / "seconds"
SEAL = 1763164799999
FIXED = "BTC ETH XRP TRX LINK ZEC BNB DOGE SOL SUI 1000PEPE WLD ORDI 1000BONK WIF ENA".split()
ROSTER = {s+"USDT" for s in FIXED}
stamp_re = re.compile(r"^([A-Z0-9]+)-aggTrades-(\d{4}-\d{2}(?:-\d{2})?)\.zip$")

def roster():
    result = set(ROSTER)
    path = WAVE / "ROSTER_25.json"
    if path.exists():
        result.update(re.findall(r'"([A-Z0-9]+USDT)"', path.read_text(encoding="utf-8-sig")))
    return result

def safe_name(path):
    match = stamp_re.fullmatch(path.name)
    if not match:
        return None
    symbol, date = match.groups()
    if (len(date)==7 and date >= "2025-11") or date > "2025-11-14":
        return None
    if date < "2020-01":
        return None
    return symbol, date

def archives():
    monthly, daily = {}, {}
    for venue, prefix in [("um", RAW/"futures"/"um"), ("spot", RAW/"spot")]:
        for freq, target in [("monthly",monthly),("daily",daily)]:
            for symbol in roster():
                for p in (prefix/freq/"aggTrades"/symbol).glob("*.zip"):
                    meta=safe_name(p)
                    if meta and meta[0]==symbol:
                        target[venue,symbol,meta[1]]=p
    # Prefer existing monthly archive; inventory also retains daily files for gap recovery.
    results=[(v,s,day,p) for (v,s,day),p in monthly.items()]
    results+= [(v,s,day,p) for (v,s,day),p in daily.items() if (v,s,day[:7]) not in monthly]
    return results

class InvalidAggregateOrder(ValueError):
    """Aggregate intervals cannot establish constituent execution order."""

def reduce_seconds(x):
    ts=x.ts.to_numpy(dtype=np.int64,copy=False)
    if ts[0]>=100000000000000:
        ts=ts//1000
    assert ts.min()>=1577836800000 and ts.max()<=SEAL
    first=x.first_id.to_numpy(np.int64)
    last=x.last_id.to_numpy(np.int64)
    if not (np.all(ts[1:]>=ts[:-1]) and np.all(first[1:]>last[:-1]) and np.all(last>=first)):
        raise InvalidAggregateOrder("Input trade timestamps or constituent-ID intervals overlap")
    sec=ts//1000
    px=x.px.to_numpy(np.float64)
    qty=x.qty.to_numpy(np.float64)
    starts=np.r_[0,np.flatnonzero(sec[1:]!=sec[:-1])+1]
    ends=np.r_[starts[1:],len(ts)]-1
    base=sec[starts]*1000
    at999=np.searchsorted(ts,base+999)
    maker=x.maker.to_numpy()
    buy=np.where(maker,0,qty)
    values=dict(sec=sec[starts].astype("int32"),o=px[starts],h=np.maximum.reduceat(px,starts),
                l=np.minimum.reduceat(px,starts),c=px[ends],vol=np.add.reduceat(qty,starts),
                buy=np.add.reduceat(buy,starts),first_ms=(ts[starts]-base).astype("int16"),
                last_ms=(ts[ends]-base).astype("int16"),n=np.add.reduceat(last-first+1,starts),
                agg_n=ends-starts+1)
    # First four constituent trade prices, from the open and from ms 999.
    # Missing positions flow into the following occupied second in the execution loader.
    counts=last-first+1
    order_end=np.cumsum(counts)
    order_begin=order_end-counts+1
    for prefix,start in [("p",starts),("e",at999)]:
        valid=start<=ends
        ix=np.minimum(start,len(ts)-1)
        for k in range(4):
            target=order_begin[ix]+k
            at=np.minimum(np.searchsorted(order_end,target),len(ts)-1)
            mask=valid & (at<=ends) & (order_begin[at]<=target) & (target<=order_end[at])
            values[prefix+str(k)]=np.where(mask,px[at],np.nan)
    return pd.DataFrame(values)

def convert(venue,symbol,label,path,output=CACHE):
    try:
        return convert_aggregates(venue,symbol,label,path,output)
    except InvalidAggregateOrder:
        from individual_tape import rebuild
        return rebuild(venue,symbol,label,output)

def convert_aggregates(venue,symbol,label,path,output=CACHE):
    meta=safe_name(path)
    assert meta==(symbol,label)
    out=output/venue/symbol
    out.mkdir(parents=True,exist_ok=True)
    tag=out/("DONE_"+label)
    if tag.is_file():
        return
    checksum=Path(str(path)+".CHECKSUM")
    if checksum.exists():
        expected=checksum.read_text(encoding="ascii").strip().split()[0].lower()
        with path.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==expected,(path,"checksum")
    pieces={}
    rows=0
    spill=None
    with zipfile.ZipFile(path) as z:
        names=[n for n in z.namelist() if n.lower().endswith(".csv")]
        assert len(names)==1 and Path(names[0]).stem==path.stem
        with z.open(names[0]) as f:
            header=not f.peek(1)[:1].isdigit()
            names=["agg","px","qty","first_id","last_id","ts","maker","unused"]
            for x in pd.read_csv(f,header=None,names=names[:8 if venue=="spot" else 7],skiprows=int(header),
                    usecols=[1,2,3,4,5,6],dtype={"px":"float64","qty":"float64","first_id":"int64",
                    "last_id":"int64","ts":"int64","maker":"bool"},chunksize=250000):
                rows+=len(x)
                ms=x.ts.to_numpy()
                scale=1000000 if ms[0]>=100000000000000 else 1000
                assert ms.max()//(scale//1000)<=SEAL
                if spill is not None:
                    x=pd.concat([spill,x],ignore_index=True)
                ts=x.ts.to_numpy()
                i=np.searchsorted(ts,(ts[-1]//scale)*scale)
                spill=x.iloc[i:].copy()
                if i:
                    b=reduce_seconds(x.iloc[:i])
                    for day,v in b.groupby(b.sec//86400,sort=False):
                        pieces.setdefault(int(day),[]).append(v)
                        # Release completed UTC days promptly for the local consumer.
                        for old in list(pieces):
                            if old<day:
                                finish(old,pieces.pop(old),out,label)
            if spill is not None:
                b=reduce_seconds(spill)
                pieces.setdefault(int(b.sec.iat[0])//86400,[]).append(b)
    for day,parts in pieces.items():
        finish(day,parts,out,label)
    if not rows:
        raise ValueError(f"{path} empty")
    tag.write_text(json.dumps({"input":path.name,"rows":rows,"sha256":expected if checksum.exists() else None}),encoding="utf-8")

def finish(day,parts,out,label):
    date=(dt.date(1970,1,1)+dt.timedelta(days=int(day))).isoformat()
    assert date.startswith(label) and date<="2025-11-14",(date,label)
    target=out/(date+".parquet")
    b=pd.concat(parts,ignore_index=True)
    assert b.sec.is_monotonic_increasing and b.sec.is_unique
    tmp=target.with_suffix(".tmp."+str(os.getpid()))
    b.to_parquet(tmp,index=False,compression="zstd")
    os.replace(tmp,target)

def sortkey(rec):
    v,s,d,p=rec
    # Prioritize a common real day, then a contiguous history for all leaders and followers.
    return (d!="2025-11-14",d,v!="um",s not in ("BTCUSDT","ETHUSDT","SOLUSDT"),s)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--lane",choices=["um","spot","all"],default="all")
    args=parser.parse_args()
    if os.name=="nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
    failures=[]
    for v,s,d,p in sorted(archives(),key=sortkey):
        if args.lane not in ("all",v):
            continue
        try:
            convert(v,s,d,p)
            print(v,s,d,"ok",flush=True)
        except Exception as exc:
            failures.append([str(p),repr(exc)])
            print(v,s,d,repr(exc),flush=True)
            (HERE/("ingest_errors_"+args.lane+".json")).write_text(json.dumps(failures),encoding="utf-8")
    return int(bool(failures))

if __name__=="__main__":
    sys.exit(main())

