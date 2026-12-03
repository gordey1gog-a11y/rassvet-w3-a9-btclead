"""Reconstruct signals and exact constituent fills from the checksum-verified individual trade file."""
import calendar
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile
import numpy as np
import pandas as pd

def rebuild(venue,symbol,label,output):
    from ingest import SEAL,finish,reduce_seconds
    from cloud_pilot import get
    assert venue in ("um","spot") and symbol.isalnum() and symbol.endswith("USDT")
    lo=dt.date.fromisoformat(label+"-01" if len(label)==7 else label)
    hi=lo.replace(day=calendar.monthrange(lo.year,lo.month)[1]) if len(label)==7 else lo
    assert dt.date(2020,1,1)<=lo<=hi<=dt.date(2025,11,14)
    unit="monthly" if len(label)==7 else "daily"
    tag=f"{symbol}-trades-{label}"
    prefix="futures/um" if venue=="um" else "spot"
    out=output/venue/symbol;out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="individual_",dir=out) as name:
        work=Path(name);archive=work/(tag+".zip");bars=work/"days";bars.mkdir()
        get(f"https://data.binance.vision/data/{prefix}/{unit}/trades/{symbol}/{tag}.zip",archive)
        digest=Path(str(archive)+".CHECKSUM").read_text().split()[0].lower()
        with archive.open("rb") as src:assert hashlib.file_digest(src,"sha256").hexdigest()==digest
        pieces={};rows=0;last_stamp=-1;last_id=-1;spill=None
        with zipfile.ZipFile(archive) as z:
            csvs=[v for v in z.namelist() if v.lower().endswith(".csv")]
            assert len(csvs)==1 and Path(csvs[0]).stem==tag
            with z.open(csvs[0]) as src:
                names=["first_id","px","qty","quote","ts","maker"]+(["best_match"] if venue=="spot" else [])
                reader=pd.read_csv(src,header=None,names=names,usecols=["first_id","px","qty","ts","maker"],
                    skiprows=int(not src.peek(1)[:1].isdigit()),dtype={"first_id":"int64","ts":"int64","maker":"bool"},chunksize=180000)
                for frame in reader:
                    rows+=len(frame);stamp=frame.ts.to_numpy(np.int64)
                    if stamp[0]>=100000000000000:frame["ts"]=stamp//1000
                    stamp=frame.ts.to_numpy(np.int64);ids=frame.first_id.to_numpy(np.int64)
                    if stamp[0]<last_stamp or ids[0]<=last_id or np.any(np.diff(stamp)<0) or np.any(np.diff(ids)<=0):
                        raise ValueError(f"Individual tape requires chronological repair in {tag}")
                    last_stamp,last_id=int(stamp[-1]),int(ids[-1])
                    assert last_stamp<=SEAL
                    frame["last_id"]=ids
                    if spill is not None:frame=pd.concat([spill,frame],ignore_index=True)
                    stamp=frame.ts.to_numpy(np.int64)
                    split=np.searchsorted(stamp,(stamp[-1]//1000)*1000)
                    spill=frame.iloc[split:].copy()
                    if split:
                        block=reduce_seconds(frame.iloc[:split])
                        for day,g in block.groupby(block.sec//86400,sort=False):
                            for old in [d for d in pieces if d<int(day)]:finish(old,pieces.pop(old),bars,label)
                            pieces.setdefault(int(day),[]).append(g)
        assert rows and spill is not None
        block=reduce_seconds(spill);pieces.setdefault(int(block.sec.iat[0])//86400,[]).append(block)
        for day,g in pieces.items():finish(day,g,bars,label)
        days=sorted(bars.glob("*.parquet"))
        assert days and all(lo.isoformat()<=f.stem<=hi.isoformat() for f in days)
        for f in days:os.replace(f,out/f.name)
        receipt={"input":archive.name,"rows":rows,"sha256":digest,"basis":"individual executions after invalid aggregate ordering"}
        tmp=out/("DONE_"+label+".new");tmp.write_text(json.dumps(receipt));os.replace(tmp,out/("DONE_"+label))
        print("verified independent individual tape",venue,symbol,label,rows,len(days),flush=True)

