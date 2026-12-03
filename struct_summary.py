"""Lightweight funded daily ledgers returned independently of the exact trade archives."""
from pathlib import Path
import shutil
import duckdb
from stream_paths import EXITS
import pandas as pd

def write():
    source=Path("struct-output");out=Path("path-summary");out.mkdir(exist_ok=True)
    for name in ("coverage.csv","unresolved.json","series.json","tree_tests.json"):shutil.copyfile(source/name,out/name)
    if (source/"null").is_dir():
        for path in (source/"null").iterdir():shutil.copyfile(path,out/("null_"+path.name))
    paths=sorted(source.glob("*/*/????-??-??.parquet"))
    paths=[p for p in paths if p.parents[1].name not in ("labels","features","explain","discovery")]
    inputs=list(source.glob("discovery/*/*.parquet"))
    if inputs:
        db=duckdb.connect(config={"threads":1,"memory_limit":"600MB"})
        db.read_parquet([p.as_posix() for p in inputs]).write_parquet((out/"discovery_events.parquet").as_posix(),compression="zstd")
        db.close()
    explain=list(source.glob("explain/*/*.parquet"))
    if explain:
        data=pd.concat((pd.read_parquet(p) for p in explain),ignore_index=True)
        fields=["symbol","threshold","sample","offset_s","factor"]
        data.groupby(fields,as_index=False)[["sampled","available","measured","abnormal"]].sum().to_parquet(out/"reversal_counts.parquet",index=False)
    if not paths:return
    con=duckdb.connect(config={"threads":2,"memory_limit":"1800MB","temp_directory":"summary-sort"})
    keys=pd.DataFrame([(p.as_posix(),p.parents[1].name) for p in paths],columns=["path","pair"]);con.register("part",keys)
    ids=pd.DataFrame(list(enumerate(EXITS)),columns=["code","exit_id"]);con.register("exit_ids",ids)
    inpaths="["+",".join("'"+p.as_posix()+"'" for p in paths)+"]"
    con.execute(f"""CREATE VIEW populated AS SELECT p.*,s.pair,
      CAST(epoch_ms(signal_ts) AS DATE) AS signal_day,
      CAST(date_trunc('quarter',epoch_ms(exit_ts)) AS DATE) AS settlement_quarter,
      coalesce(isfinite(gross_bp) AND isfinite(net_bp),false) AS valid
      FROM read_parquet({inpaths},filename=true,union_by_name=true) p
      JOIN part s ON s.path=p.filename""")
    # Split day and actual completion quarter so no selector can borrow an unsettled training outcome.
    sql="""SELECT pair,signal_day,settlement_quarter,"window" window_s,threshold,delay,exit_id,
      count(*) fills,count(*) FILTER(WHERE valid) n,count(*) FILTER(WHERE uncertain_funding) unknown_funding,
      sum(gross_bp) FILTER(WHERE valid) gross_sum,sum(net_bp) FILTER(WHERE valid) net_sum,
      count(*) FILTER(WHERE valid AND net_bp>0) wins,sum(greatest(net_bp,0)) FILTER(WHERE valid) gain,
      sum(least(net_bp,0)) FILTER(WHERE valid) loss,max(exit_ts) AS max_settlement_ms,
      sum(seal_clipped::BIGINT) seal_clipped FROM populated JOIN exit_ids
      ON (exit_mask::BIGINT & (1::BIGINT<<code::INTEGER))<>0 GROUP BY ALL"""
    con.execute("COPY ("+sql+") TO 'path-summary/funded_daily.parquet' (FORMAT parquet,COMPRESSION zstd)")
    contrasts=con.execute("""SELECT pair,"window" window_s,threshold,delay,exit_id,
        fresh_signal,CASE WHEN NOT isfinite(already_bp) OR already_bp IS NULL THEN -1
                          WHEN already_bp>0 THEN 1 ELSE 0 END already_followed,
        count(*) fills,count(*) FILTER(WHERE valid) n,sum(gross_bp) FILTER(WHERE valid) gross_sum,
        sum(net_bp) FILTER(WHERE valid) net_sum FROM populated JOIN exit_ids
        ON (exit_mask::BIGINT & (1::BIGINT<<code::INTEGER))<>0 GROUP BY ALL""").df()
    contrasts.to_parquet(out/"hypothesis_costs.parquet",index=False,compression="zstd")
    con.close()
if __name__=="__main__":write()

