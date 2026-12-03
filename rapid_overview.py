"""Reconcile economical, fixed H7 evidence from completed source artifacts one month at a time."""
from pathlib import Path
import csv
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
import duckdb
import pandas as pd

REPO="gordey1gog-a11y/rassvet-w3-a9-btclead"
OUT=Path("overview");OUT.mkdir(exist_ok=True)
def api(path):
    return json.loads(subprocess.check_output(["gh","api","repos/"+REPO+path]))
def family(pair):
    venue,s,a=pair.split("_")
    return venue+"_"+(s if s in ("BTCUSDT","ETHUSDT") else "ALT_TO_BTC")
def main():
    from wave_rollup import Curves,folds
    con=duckdb.connect(config={"threads":2,"memory_limit":"3500MB","temp_directory":"fold_scratch"})
    curves=Curves()
    receipts=[];base=[];peaks=[];coverage=[];responses=[];calendar_stats=[];lag_stats=[]
    for run in (47022757686,47028296578):
        success={r["name"][9:-1] for r in api(f"/actions/runs/{run}/jobs?per_page=100")["jobs"]
                 if r["name"].startswith("measure (") and r["conclusion"]=="success"}
        items=api(f"/actions/runs/{run}/artifacts?per_page=100")["artifacts"]
        for a in sorted(items,key=lambda x:x["name"]):
            title=a["name"]
            if not re.fullmatch(r"research-\d{4}-\d{2}",title) or title[9:] not in success:continue
            if not "2020-01"<=title[9:]<="2025-11":raise ValueError("outside seal")
            arc=Path("month.zip")
            with arc.open("wb") as fd:
                subprocess.run(["gh","api",f"repos/{REPO}/actions/artifacts/{a['id']}/zip"],stdout=fd,check=True)
            with arc.open("rb") as fd:digest="sha256:"+hashlib.file_digest(fd,"sha256").hexdigest()
            assert digest==a["digest"]
            with zipfile.ZipFile(arc) as z:
                for fn in z.namelist():
                    m=re.fullmatch(r"((?:spot|um)_[A-Z0-9]+USDT_[A-Z0-9]+USDT)/(coverage.csv|cor.parquet|economics.parquet|response.parquet|lags.parquet)",fn)
                    if not m:continue
                    pair,kind=m.groups()
                    source=Path("scan."+kind.split(".")[-1])
                    with z.open(fn) as src,source.open("wb") as dst:shutil.copyfileobj(src,dst,4*1024*1024)
                    if kind=="coverage.csv":
                        rows=pd.read_csv(source);rows["pair"]=pair;coverage.append(rows)
                    elif kind=="economics.parquet":
                        flags=con.execute("""SELECT day,count(DISTINCT seed) FILTER(WHERE seed>0) active_seeds,
                           sum(n) FILTER(WHERE seed=0) real_fill_grid_count,sum(excluded) FILTER(WHERE seed=0) funding_exclusions_grid_count
                           FROM read_parquet(?) GROUP BY day""",[str(source)]).df()
                        flags["pair"]=pair;calendar_stats.append(flags)
                        tab=con.execute("""SELECT day,seed,n,gross_sum,net_sum,wins,excluded FROM read_parquet(?)
                            WHERE "window"=15 AND threshold=20 AND hold=16 AND delay=2 AND first_crossing=1""",[str(source)]).df()
                        tab["pair"]=pair;tab["family"]=family(pair);base.append(tab)
                    elif kind=="cor.parquet":
                        tab=con.execute("""WITH c AS (SELECT day,lag,(xy-sx*sy/n)/nullif(sqrt(greatest(0,(xx-sx*sx/n)*(yy-sy*sy/n))),0) rho FROM read_parquet(?))
                            SELECT day,arg_max(lag,rho) lag_s,max(rho) rho FROM c GROUP BY day""",[str(source)]).df()
                        tab["pair"]=pair;peaks.append(tab)
                    elif kind=="response.parquet":
                        tab=con.execute("""SELECT day,sum(n_remaining_10) n10,sum(sum_remaining_10) remaining_10,
                            sum(n_response_10) ratio_n,sum(sum_response_10) ratio_sum
                            FROM read_parquet(?) WHERE "window"=15 AND threshold=20 AND stratum='day' GROUP BY day""",[str(source)]).df()
                        tab["pair"]=pair;responses.append(tab)
                    if kind=="lags.parquet":
                        tab=con.execute("""SELECT day,sum(n) FILTER(WHERE type='match_bin') events,
                           sum(n) FILTER(WHERE type='match_bin' AND seconds BETWEEN 0 AND 1) matched_by_1s,
                           sum(n) FILTER(WHERE type='match_bin' AND seconds=-1) censored_60s,
                           sum(n) FILTER(WHERE type='lag_bin' AND seconds=1) first_increment_at_1s
                           FROM read_parquet(?) WHERE "window"=15 AND threshold=20 GROUP BY day""",[str(source)]).df()
                        tab["pair"]=pair;lag_stats.append(tab)
                    if kind in ("response.parquet","cor.parquet","lags.parquet"):
                        curves.add(con,source,pair,title[9:],kind)
                    if kind=="economics.parquet":
                        dest=Path("econ_cache")/pair/(title[9:]+".parquet");dest.parent.mkdir(parents=True,exist_ok=True)
                        source.replace(dest)
                    else:source.unlink()
            receipts.append(dict(month=title[9:],artifact=a["id"],published_sha256=digest,run=run));arc.unlink()
            print("verified overview month",title,flush=True)
    cov=pd.concat(coverage,ignore_index=True);assert cov.day.max()<="2025-11-14" and not cov.duplicated(["pair","day"]).any()
    cov.to_parquet(OUT/"coverage.parquet",index=False)
    if calendar_stats:pd.concat(calendar_stats,ignore_index=True).to_parquet(OUT/"calendar_execution.parquet",index=False)
    if lag_stats:pd.concat(lag_stats,ignore_index=True).to_parquet(OUT/"daily_primary_lag.parquet",index=False)
    cov[["pair","day"]].to_csv(OUT/"pair_days.csv",index=False)
    bd=pd.concat(base,ignore_index=True);bd.to_parquet(OUT/"fixed_day_seeds.parquet",index=False,compression="zstd")
    pd.concat(peaks,ignore_index=True).to_parquet(OUT/"xc_peak.parquet",index=False)
    pd.concat(responses,ignore_index=True).to_parquet(OUT/"response_10s.parquet",index=False)
    g=bd[bd.seed==0].groupby("family")[["n","gross_sum","net_sum","wins","excluded"]].sum()
    g["gross_bp"]=g.gross_sum/g.n;g["net_bp"]=g.net_sum/g.n;g["hit"]=g.wins/g.n
    g.to_csv(OUT/"FIXED_HEADLINE.csv")
    (OUT/"receipts.json").write_text(json.dumps(receipts,indent=2))
    curves.flush(OUT)
    con.close()
if __name__=="__main__":main()

