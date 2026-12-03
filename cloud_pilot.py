"""Independent, bounded single-day diagnostic for public historical market data."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile
import numpy as np
import pandas as pd
from ingest import convert, SEAL
from measure import dense,eventset,response,exact_fill,xcorr

def get(url,path):
    subprocess.run(["curl","--fail","--location","--silent","--show-error","--retry","3","-o",str(path),url],check=True)
    subprocess.run(["curl","--fail","--location","--silent","--show-error","--retry","3","-o",str(path)+".CHECKSUM",url+".CHECKSUM"],check=True)
    with path.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==Path(str(path)+".CHECKSUM").read_text().split()[0]

def main(date):
    assert date in ("2024-08-01","2025-11-14")
    root=Path("diagnostic-cache");root.mkdir(exist_ok=True)
    start=int(pd.Timestamp(date,tz="UTC").timestamp())
    tapes={}
    for s in ("BTCUSDT","ETHUSDT","SOLUSDT"):
        name=f"{s}-aggTrades-{date}.zip"; p=root/name
        get(f"https://data.binance.vision/data/futures/um/daily/aggTrades/{s}/{name}",p)
        convert("um",s,date,p,root)
        tapes[s]=pd.read_parquet(root/"um"/s/(date+".parquet"))
    # Sealed daily funding observations. Never request the full November 2025 monthly archive.
    payments={}
    for s in tapes:
        if date=="2025-11-14":
            import urllib.parse
            query=urllib.parse.urlencode(dict(symbol=s,startTime=start*1000,endTime=min(SEAL,(start+86400)*1000-1),limit=1000))
            try:
                result=subprocess.check_output(["curl","-fsSL","--retry","2","https://fapi.binance.com/fapi/v1/fundingRate?"+query])
                rates=json.loads(result)
                assert isinstance(rates,list) and rates and all(start*1000<=x["fundingTime"]<=SEAL for x in rates)
                payments[s]=[(int(x["fundingTime"]),float(x["fundingRate"]),float(x["markPrice"])) for x in rates]
            except Exception:
                payments[s]=json.loads(Path("public_settlements.json").read_text()).get(s) or None
        else:
            name=f"{s}-fundingRate-{date[:7]}.zip";path=root/name
            get(f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{s}/{name}",path)
            table=pd.read_csv(path);assert table.calc_time.max()<=SEAL
            payments[s]=[(int(x.calc_time),float(x.last_funding_rate),None) for x in table.itertuples() if start*1000<=x.calc_time<(start+86400)*1000]
    for s,settles in payments.items():
        if not settles or all(row[2] is not None for row in settles):continue
        name=f"{s}-1m-{date}.zip";path=root/(s+"-marks.zip")
        get(f"https://data.binance.vision/data/futures/um/daily/markPriceKlines/{s}/{name}",path)
        frame=pd.read_csv(path,header=None,usecols=[0,1],names=["t","o"])
        frame=frame[pd.to_numeric(frame.t,errors="coerce").notna()]
        marks=dict(zip(frame.t.astype("int64"),frame.o.astype(float)))
        assert marks and max(marks)+59999<=SEAL
        payments[s]=[(t,r,m if m is not None else marks.get(t//60000*60000)) for t,r,m in settles]
    stats=[];allcorr=[];sources=[]
    for s,f in tapes.items():
        assert f.sec.min()>=start and f.sec.max()<start+86400
        sources.append(dict(coin=s,day=date,bars=len(f),trades=int(f.n.sum()),aggregate_prints=int(f.agg_n.sum()),
                       first_ts=int(f.sec.iat[0])*1000+int(f.first_ms.iat[0]),last_ts=int(f.sec.iat[-1])*1000+int(f.last_ms.iat[-1])))
    pd.DataFrame(sources).to_csv("pilot_rollcall_"+date+".csv",index=False)
    for s,a in [("BTCUSDT","SOLUSDT"),("ETHUSDT","SOLUSDT"),("SOLUSDT","BTCUSDT"),("BTCUSDT","ETHUSDT"),("ETHUSDT","BTCUSDT")]:
        leader=dense(tapes[s],start,start+86400);alt=dense(tapes[a],start,start+86400)
        fresh=np.zeros(86400,dtype=bool);fresh[tapes[a].sec.to_numpy()-start]=True
        events=eventset(leader,start,start)
        resp=response(leader,alt,start,start,events,fresh)
        if resp.empty:continue
        for lag,n,xy,sx,sy,xx,yy in xcorr(np.r_[np.nan,leader],np.r_[np.nan,alt],1,86401):
            denom=(xx-sx*sx/n)*(yy-sy*sy/n)
            allcorr.append(dict(day=date,leader=s,follower=a,lag=lag,n=n,corr=(xy-sx*sy/n)/np.sqrt(denom) if denom>0 else None))
        for (w,r),records in resp.loc[resp.crossing].groupby(["window","threshold"]):
            records=records.sort_values("signal_sec")
            sig=records.signal_sec.to_numpy(np.int64)
            side=records.side.to_numpy()
            f=tapes[a];times=f.sec.to_numpy(np.int64)*1000+f.first_ms.to_numpy()
            for delay in (1,2,5):
                row,et,ep,third,ref,valid=exact_fill(f,sig,delay)
                for hold in (1,4,16,64):
                    ex=np.searchsorted(times,(et//1000+hold)*1000)
                    ok=valid & (ex<len(times));ei=np.minimum(ex,len(times)-1)
                    xt=times[ei]
                    gross=side*(f.o.to_numpy()[ei]/ep-1)*10000
                    slip=np.maximum(2.,side*(third/ref-1)*10000)+2
                    fund=np.zeros(len(sig))
                    for settle,rate,mark in payments[a] or []:
                        mask=(et<settle)&(xt>=settle)
                        if np.any(mask):
                            fund[mask]=np.nan if mark is None else fund[mask]+side[mask]*rate*mark/ep[mask]*10000
                    if payments[a] is None:fund[:]=np.nan
                    net=gross-12-slip-fund
                    # Keep one open position per ordered pair/configuration within this day.
                    used=[];free=-1
                    for i in np.flatnonzero(ok):
                        if et[i]>free:used.append(i);free=xt[i]
                    if not used:continue
                    idx=np.asarray(used);matched=idx[np.isfinite(net[idx])]
                    st=dict(day=date,leader=s,follower=a,window_s=int(w),threshold_bp=int(r),delay_s=delay,hold_s=hold,
                            n_events=len(sig),n_fills=len(idx),n_complete=len(matched),
                            gross_before_funding_verification=float(np.mean(gross[idx])),
                            gross_bp=float(np.mean(gross[matched])) if len(matched) else None,
                            net_bp=float(np.mean(net[matched])) if len(matched) else None,
                            fees_bp=12,mean_slip_bp=float(np.mean(slip[idx])),
                            hits=float(np.mean(net[matched]>0)) if len(matched) else None,
                            mean_10s_after_bp=float(records.remaining_10.mean()),
                            followed_fraction_10s=float(records.response_10.mean()),
                            first_response_median_s=float(records.first_lag_s.median()),
                            share_first_observed=float(records.first_lag_s.notna().mean()))
                    stats.append(st)
    pd.DataFrame(stats).to_csv("pilot_economics_"+date+".csv",index=False)
    pd.DataFrame(allcorr).to_csv("pilot_xcorr_"+date+".csv",index=False)
    # Machine-readable summary includes blocked funding coverage instead of substituting zero.
    pick=[r for r in stats if r["leader"]=="BTCUSDT" and r["follower"]=="SOLUSDT" and r["window_s"]==15 and r["threshold_bp"]==20 and r["delay_s"]==2 and r["hold_s"]==16]
    print(json.dumps({"date":date,"rollcall":sources,"prespecified_cell":pick}),flush=True)
if __name__=="__main__":main(sys.argv[1])

