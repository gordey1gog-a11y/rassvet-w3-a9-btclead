"""Disk-backed quarterly evaluation with a common UTC-day cluster across pairs."""
import json
import numpy as np
import pandas as pd
from scipy.stats import norm



def evaluate(con,cov,trial,configs,atom):
    key="family,w,r,branch,delay,hold"
    eligible=[];history=[]
    for q in sorted(cov.day.dt.to_period("Q").unique()):
        start=q.start_time
        for pair,g in cov.groupby("pair"):
            pre=g[g.day<start]
            if len(pre) and pre.day.min()<=start-pd.DateOffset(months=12) and pre.day.dt.to_period("M").nunique()>=12:
                eligible.append((pair,start.date()))
                observed=set(pre.day.dt.to_period("M"));prior_end=start.to_period("M")-1
                history.append(dict(pair=pair,test_fold=start.date(),first_prior_day=str(pre.day.min().date()),
                    last_prior_day=str(pre.day.max().date()),prior_months=len(observed),prior_days=pre.day.nunique(),
                    most_recent_12_months_complete=all(prior_end-i in observed for i in range(12))))
    if not eligible:return None
    eligibility=pd.DataFrame(eligible,columns=["pair","test_fold"])
    atom(pd.DataFrame(history),"ELIGIBLE_PAIR_FOLDS_A9.csv")
    con.register("eligibility",eligibility)
    cc=cov.sort_values(["pair","day"]).copy()
    cc["month"]=cc.day.dt.to_period("M")
    cc["segment"]=cc.groupby(["pair","month"]).day.transform(lambda x:x.diff().ne(pd.Timedelta(days=1)).cumsum())
    cc["segment_days"]=cc.groupby(["pair","month","segment"]).day.transform("size")
    controls=cc.loc[cc.segment_days>=2,["pair","day"]]
    if controls.empty:return None
    con.register("shift_days",controls)
    con.execute("CREATE TEMP VIEW comparable AS SELECT r.* FROM runs r JOIN shift_days s ON s.pair=r.pair AND s.day=r.day::DATE")
    con.execute(f"""CREATE TEMP TABLE train_scores AS SELECT test_fold,
            seed,family,"window" AS w,threshold AS r,first_crossing AS branch,delay,hold,
            sum(net_sum)/nullif(sum(n),0) train_bp,sum(n) train_n
        FROM comparable JOIN eligibility USING(pair) WHERE day::DATE<test_fold
        GROUP BY ALL""")
    con.execute(f"""CREATE TEMP TABLE selected AS SELECT * FROM train_scores WHERE train_bp>0
        QUALIFY row_number() OVER(PARTITION BY test_fold,seed,family,w,r,branch,delay ORDER BY train_bp DESC,hold)=1""")
    con.execute(f"""CREATE TEMP VIEW blind_source AS SELECT r.day::DATE AS day,r.fold,r.seed,r.pair,
        CASE WHEN r.family LIKE '%ALT_TO_BTC' THEN split_part(r.pair,'_',2) ELSE r.coin END coin,
        r.family,r."window" AS w,r.threshold AS r,r.first_crossing AS branch,r.delay,r.hold,
        r.n,r.net_sum,r.gross_sum,r.wins,r.gain,r.loss,
        CASE WHEN s.hold IS NULL THEN false ELSE true END frozen
        FROM comparable r JOIN eligibility e ON e.pair=r.pair AND e.test_fold=r.fold
        JOIN train_scores t ON t.test_fold=r.fold AND t.seed=r.seed AND t.family=r.family
            AND t.w=r."window" AND t.r=r.threshold AND t.branch=r.first_crossing AND t.delay=r.delay AND t.hold=r.hold
        LEFT JOIN selected s ON s.test_fold=t.test_fold AND s.seed=t.seed AND s.family=t.family
            AND s.w=t.w AND s.r=t.r AND s.branch=t.branch AND s.delay=t.delay AND s.hold=t.hold""")
    # A frozen policy can choose a different exit each quarter. Hold zero denotes that single policy.
    con.execute("CREATE TEMP VIEW blind AS SELECT * REPLACE(false AS frozen) FROM blind_source UNION ALL SELECT * REPLACE(0 AS hold) FROM blind_source WHERE frozen")
    q=lambda sql:con.execute(sql).fetchdf()
    atom(q("SELECT * FROM selected ORDER BY test_fold,seed,family,w,r,branch,delay"),"CHOSEN_EXIT_BY_FOLD_A9.csv")
    # Persist daily aggregates (not individual null trades) before computing the adjusted intervals.
    con.execute(f"""CREATE TEMP TABLE byday AS SELECT seed,{key},day,frozen,sum(n) n,sum(net_sum) pnl,
        sum(gross_sum) gross,sum(wins) wins,sum(gain) gain,sum(loss) loss FROM blind GROUP BY ALL""")
    totals=q(f"""SELECT seed,{key},frozen,count(*) AS "days",sum(n) n,sum(pnl) pnl,sum(gross) gross,
        sum(wins) wins,sum(gain) gain,sum(loss) loss,sum(pnl*pnl) pp,sum(n*n) nn,sum(pnl*n) pn
        FROM byday GROUP BY ALL""")
    bycoin=q(f"""WITH t AS (SELECT seed,{key},frozen,coin,sum(net_sum) pnl FROM blind GROUP BY ALL)
        SELECT seed,{key},frozen,count(*) coins_total,count(*) FILTER(WHERE pnl>0) coins_pos FROM t GROUP BY ALL""")
    byyear=q(f"""WITH t AS (SELECT seed,{key},frozen,year(day) yr,sum(pnl) pnl FROM byday GROUP BY ALL)
        SELECT seed,{key},frozen,count(*) years_total,count(*) FILTER(WHERE pnl>0) years_pos FROM t GROUP BY ALL""")
    idx=["seed"]+key.split(",")+["frozen"]
    t=totals.merge(bycoin,on=idx,validate="one_to_one").merge(byyear,on=idx,validate="one_to_one")
    t=t[t.n>0].copy()
    center=t.pnl/t.n
    se=np.sqrt(np.maximum(0,(t.pp-2*center*t.pn+center**2*t.nn)*t.days/(t.days-1).replace(0,np.nan)))/t.n
    z=norm.ppf(1-.05/configs/2);t["ci_low"]=center-z*se;t["ci_high"]=center+z*se
    t["net_bp"]=center;t["gross_bp"]=t.gross/t.n
    t["criteria_before_null"]=(center>0)&(t.ci_low>0)&(t.years_pos>=3)&(t.coins_pos>=.60*t.coins_total)
    # A rule selected in some quarters can have separately unselected observations: only selected folds enter its pass count.
    frozen=t[t.frozen]
    counts=frozen.groupby("seed").agg(attempts=("n","size"),passes=("criteria_before_null","sum"),
                        positive=("net_bp",lambda v:(v>0).sum())).reindex(range(21),fill_value=0)
    observed_seeds=set(q("SELECT DISTINCT seed FROM train_scores").seed)&set(q("SELECT DISTINCT seed FROM byday").seed)
    p95=float(counts.loc[1:,"passes"].quantile(.95)) if observed_seeds==set(range(21)) else np.nan
    counts["null_p95"]=p95;counts["seed_observed_in_training_and_test"]=counts.index.isin(observed_seeds)
    atom(counts.reset_index(),"NOISE_COUNTS_A9.csv")
    atom(frozen,"FROZEN_METRICS_A9.csv")
    for field in ("year(day)","coin","fold"):
        alias="year" if field=="year(day)" else field
        report=q(f"""SELECT {key},{field} AS stratum,frozen,sum(n) n,sum(gross_sum)/nullif(sum(n),0) gross_bp,
            sum(net_sum)/nullif(sum(n),0) net_bp FROM blind WHERE seed=0 GROUP BY ALL""")
        atom(report,"CLOUD_OOS_BY_"+alias.upper()+"_A9.csv")
    atom(q("""SELECT test_fold,count(distinct pair) eligible_pairs FROM eligibility GROUP BY ALL"""),"CLOUD_FOLDS_A9.csv")
    calendar=q("""SELECT DISTINCT e.test_fold,c.day,
      CASE WHEN split_part(c.pair,'_',2) IN ('BTCUSDT','ETHUSDT') THEN split_part(c.pair,'_',1)||'_'||split_part(c.pair,'_',2)
           ELSE split_part(c.pair,'_',1)||'_ALT_TO_BTC' END family
      FROM covered c JOIN eligibility e USING(pair) WHERE date_trunc('quarter',c.day)=e.test_fold""")
    con.register("calendar_days",calendar)
    den=q(f"""SELECT {key},false frozen,count(distinct day) denom FROM train_scores JOIN calendar_days USING(test_fold,family)
      WHERE seed=0 GROUP BY ALL UNION ALL SELECT family,w,r,branch,delay,0 AS hold,true frozen,count(distinct day) denom
      FROM selected JOIN calendar_days USING(test_fold,family) WHERE seed=0 GROUP BY ALL""")
    denom={tuple(row[k] for k in key.split(",")+["frozen"]):row["denom"] for row in den.to_dict("records")}
    results=[]
    for z in t[t.seed.eq(0)].itertuples():
        row=dict(family=z.family,w=z.w,r=z.r,branch=z.branch,delay=z.delay,hold=z.hold)
        years=z.years_pos;coins=z.coins_pos;gates=[]
        if z.net_bp<=0:gates.append("net_nonpositive")
        if not np.isfinite(z.ci_low) or z.ci_low<=0:gates.append("adjusted_ci")
        if years<3:gates.append("three_positive_years")
        if coins<.60*z.coins_total:gates.append("coin_breadth")
        if not z.frozen:gates.append("not_selected_by_training")
        if not np.isfinite(p95):gates.append("noise_not_run")
        elif counts.loc[0,"passes"]<=p95:gates.append("noise_pass_count")
        gates.append("feature_shift_and_boundary_replay_pending")
        results.append(dict(row,n=int(z.n),net_bp=z.net_bp,gross_bp=z.gross_bp,hit=z.wins/z.n,
            avg_win=z.gain/z.wins if z.wins else np.nan,avg_loss=z.loss/(z.n-z.wins) if z.n!=z.wins else np.nan,
            years_pos=years,years_total=z.years_total,coins_pos=coins,coins_total=z.coins_total,
            ci_low=z.ci_low,ci_high=z.ci_high,null_p95=p95,frozen=z.frozen,trades_per_day=z.n/denom[tuple(row.values())+(z.frozen,)],trades_per_observed_trade_day=z.n/z.days,
            failing_gate="|".join(gates),verdict="KILL" if len(gates)>1 or z.net_bp<=0 else "WATCH"))
    result=pd.DataFrame(results);atom(result,"OOS_GATE_DETAIL_A9.csv")
    return result

