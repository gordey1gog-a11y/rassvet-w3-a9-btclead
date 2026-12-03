"""Reduce the full observed response curves; evaluate all available fold/null economics on the runner."""
from pathlib import Path
import numpy as np
import pandas as pd

class Curves:
    def __init__(self):
        self.pieces={}
    def add(self,con,file,pair,month,kind):
        if kind=="response.parquet":
            horizons=(1,2,5,10,30,60)
            cols=[f"sum({stat}_{v}_{h}) AS {stat}_{v}_{h}" for h in horizons for v in ("response","remaining") for stat in ("sum","n")]
            sql='SELECT stratum,utc_hour,fresh,already_followed,"window" window_s,threshold,'+",".join(cols)+" FROM read_parquet(?) GROUP BY ALL"
        elif kind=="cor.parquet":
            sql="SELECT lag,"+",".join(f"sum({k}) AS {k}" for k in ("n","xy","sx","sy","xx","yy"))+" FROM read_parquet(?) GROUP BY ALL"
        else:
            sql='SELECT "window" window_s,threshold,type,seconds,sum(n)::BIGINT n FROM read_parquet(?) GROUP BY ALL'
        frame=con.execute(sql,[str(file)]).df()
        frame["pair"]=pair;frame["month"]=month
        key=kind.split(".")[0]
        self.pieces.setdefault(key,[]).append(frame)
    def flush(self,out):
        for key,frames in self.pieces.items():
            pd.concat(frames,ignore_index=True).to_parquet(out/("monthly_"+key+".parquet"),index=False,compression="zstd")

def folds(con,coverage,out):
    from fold_sql_portable import evaluate
    cov=coverage.copy();cov["day"]=pd.to_datetime(cov.day)
    con.register("covered",cov)
    con.execute("""CREATE VIEW runs AS WITH f AS (SELECT *,split_part(filename,'/',-2) pair FROM
        read_parquet('econ_cache/*/*.parquet',filename=true,union_by_name=true))
        SELECT f.*,split_part(pair,'_',3) coin,CASE WHEN split_part(pair,'_',2) IN ('BTCUSDT','ETHUSDT')
        THEN split_part(pair,'_',1)||'_'||split_part(pair,'_',2) ELSE split_part(pair,'_',1)||'_ALT_TO_BTC' END family,
        CAST(date_trunc('quarter',day::DATE) AS DATE) AS fold FROM f""")
    out.mkdir(exist_ok=True)
    stats=con.execute("""SELECT family,"window" w,threshold r,first_crossing branch,delay,hold,count(distinct pair) pairs,
        sum(n) n,sum(gross_sum)/nullif(sum(n),0) gross_bp,sum(net_sum)/nullif(sum(n),0) net_bp,
        sum(wins)/nullif(sum(n),0) hit,sum(excluded) missing_funding FROM runs WHERE seed=0 GROUP BY ALL""").df()
    stats.to_csv(out/"DESCRIPTIVE.csv",index=False)
    def save(df,name):
        df.to_csv(out/name,index=False)
    result=evaluate(con,cov,stats,6*3*4*2*3*29,atom=save)
    if result is None:
        (out/"NO_ELIGIBLE_FOLDS.txt").write_text("No eligible test quarter")

if __name__=="__main__":
    import duckdb
    c=duckdb.connect(config={"threads":2,"memory_limit":"3500MB","temp_directory":"fold_scratch"})
    folds(c,pd.read_parquet("overview/coverage.parquet"),Path("fold-results"))
    c.close()

