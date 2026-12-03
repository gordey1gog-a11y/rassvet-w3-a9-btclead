"""Resume the same shard from a previous calendar month. Each month produces a separate verifiable receipt."""
import argparse
import gzip
import json
from pathlib import Path
import pickle
import pandas as pd
import struct_remote
from stream_paths import outstanding

def main(month,shard,previous):
    plan=json.loads(Path("struct_calendar.json").read_text())
    assert month in plan["months"] and month<="2025-11" and shard in (0,1)
    directory=Path("struct-state");directory.mkdir(exist_ok=True)
    statefile=directory/"carry.gz"
    if previous:
        with gzip.open(statefile,"rb") as src:
            stamp,old_shard,state=pickle.load(src)
        assert stamp==previous and old_shard==shard
    else:state={}
    allrows=[];ends={}
    for group in plan["groups"][shard]:
        positions,target,rows=struct_remote.main(group,month,state.get(group,({},{})))
        state[group]=(positions,target)
        allrows.extend(rows)
        ends.update({pair:dict(next_day=s["next_day"],**outstanding(s),**{k:v for k,v in s.items() if k.startswith("gap_")})
            for pair,s in positions.items()})
    struct_remote.OUT.mkdir(exist_ok=True)
    fields=["pair","day","completed_trades","structural_open","fixed_open","delayed_signals","ambiguous_seconds","seal_pending_entries","gap_censored"]
    frame=pd.DataFrame(allrows) if allrows else pd.DataFrame(columns=fields)
    assert not frame.duplicated(["pair","day"]).any()
    frame.to_csv(struct_remote.OUT/"coverage.csv",index=False)
    (struct_remote.OUT/"unresolved.json").write_text(json.dumps(ends))
    import hashlib
    ready=Path("ready-universe.json")
    current=json.loads((ready if ready.exists() else Path("universe.json")).read_text())
    frozen=[row for row in current if row[2][:7]==month]
    (struct_remote.OUT/"series.json").write_text(json.dumps(dict(month=month,shard=shard,groups=plan["groups"][shard],previous=previous,
        trigger_scope="20bp_in_15s_all_delays_all_exits",source_rows=frozen,
        source_signature=hashlib.sha256(json.dumps(sorted(frozen)).encode()).hexdigest())))
    with gzip.open(statefile,"wb",compresslevel=2) as dst:pickle.dump((month,shard,state),dst,protocol=5)
    print("CLOSED MONTH",month,shard,len(frame),"pair-days",sum(x["completed_trades"] for x in allrows),"unpacked exits",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("month");p.add_argument("shard",type=int);p.add_argument("--previous",default="")
    a=p.parse_args();main(a.month,a.shard,a.previous)

