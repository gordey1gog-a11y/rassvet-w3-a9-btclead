"""On an occupied series runner, use the latest published sealed input list to cover newly paired days."""
import calendar
from collections import defaultdict
import datetime as dt
import json
import csv
from pathlib import Path
import shutil
import sys
import pandas as pd
import remote_month as research

def calendar_pairs(rows):
    by=defaultdict(set)
    for v,s,stamp,name in rows:
        if len(stamp)==7:
            if not "2020-01"<=stamp<"2025-11":raise ValueError("Invalid archive month")
            year,month=map(int,stamp.split("-"))
            dates=[str(dt.date(year,month,d)) for d in range(1,calendar.monthrange(year,month)[1]+1)]
        else:
            if not "2020-01-01"<=stamp<="2025-11-14":raise ValueError("Invalid archive date")
            dates=[stamp]
        for date in dates:by[date].add((v,s))
    out=defaultdict(set)
    for date,available in by.items():
        for v,s in available:
            if s in ("BTCUSDT","ETHUSDT"):
                for av,a in available:
                    if av=="um" and (v,s)!=(av,a):out[date[:7],v+"_"+s+"_"+a].add(date)
            elif ("um","BTCUSDT") in available:out[date[:7],v+"_"+s+"_BTCUSDT"].add(date)
    return out

def main(shard):
    current=json.loads(Path("ready-universe.json").read_text())
    initial=json.loads(Path("initial_e4_universe.json").read_text())
    coverage=calendar_pairs(initial)
    for proof in Path("backfill-proof").glob("*.json"):
        for pair,dates in json.loads(proof.read_text()).items():
            coverage[proof.stem,pair].update(dates)
    state=Path("struct-state");state.mkdir(exist_ok=True)
    pointer=state/"extra.json"
    previous=json.loads(pointer.read_text()) if pointer.exists() else {}
    absent_file=state/"absent.json"
    absent=json.loads(absent_file.read_text()) if absent_file.exists() else {}
    for key,days in previous.items():
        month,pair=key.split("/",1);coverage[month,pair].update(days)
    latest=calendar_pairs(current);missing=defaultdict(dict)
    for (m,pair),days in latest.items():
        y,k=map(int,m.split("-"))
        if (y*12+k)%2!=shard:continue
        v,s,a=pair.split("_")
        source_signature=json.dumps(sorted(row for row in current if row[2][:7]==m and tuple(row[:2]) in ((v,s),("um",a))))
        known_absent=absent.get(m+"/"+pair,{})
        verified_empty=set(known_absent.get("days",[])) if known_absent.get("input_signature")==source_signature else set()
        dates=days-coverage[m,pair]-verified_empty
        if dates:missing[m][pair]=dates
    dest=Path("delta-output");dest.mkdir(exist_ok=True)
    audit={"additional":{},"archive_coverage":{},"pending_pair_days":sum(len(ds) for pairs in missing.values() for ds in pairs.values())}
    if missing:
        m=min(missing)
        root=Path("dynamic-market");root.mkdir(exist_ok=True)
        research.ROOT=root;research.OUT=root/"research";research.OUT.mkdir(exist_ok=True)
        cached={}
        for pair,requested in sorted(missing[m].items()):
            v,s,a=pair.split("_")
            for key in [(v,s),("um",a)]:
                if key not in cached:cached[key]=research.fetch_symbol(current,*key,m)
            research.compare(m,cached[v,s],s,cached["um",a],a)
            orig=research.OUT/pair;file=orig/"coverage.csv";actual=set()
            if file.is_file():
                cv=pd.read_csv(file);actual=set(cv.day)
                if len(cv):
                    to=dest/m/pair
                    to.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copytree(orig,to)
            label=m+"/"+pair
            previous[label]=sorted(set(previous.get(label,[]))|actual)
            source_signature=json.dumps(sorted(row for row in current if row[2][:7]==m and tuple(row[:2]) in ((v,s),("um",a))))
            prior=absent.get(label,{})
            previous_absent=set(prior.get("days",[])) if prior.get("input_signature")==source_signature else set()
            absent[label]={"input_signature":source_signature,"days":sorted((previous_absent|requested)-actual),
                           "reason":"Complete source archives read; no common actual UTC day"}
            audit["additional"][label]=sorted(requested&actual);audit["archive_coverage"][label]=sorted(actual)
        if root.resolve().parent!=Path.cwd().resolve() or root.name!="dynamic-market":raise ValueError("Invalid owned staging path")
        shutil.rmtree(root)
    pointer.write_text(json.dumps(previous))
    absent_file.write_text(json.dumps(absent))
    (dest/"delta.json").write_text(json.dumps(audit))
    print("new calendar coverage",sum(len(v) for v in audit["archive_coverage"].values()),"remaining pending at input snapshot",audit["pending_pair_days"],flush=True)
def proof(month):
    dest=Path("backfill-proof");dest.mkdir(exist_ok=True)
    rows={}
    for file in Path("research-output").glob("*/coverage.csv"):
        with file.open(newline="") as src:rows[file.parent.name]=[r["day"] for r in csv.DictReader(src)]
    (dest/(month+".json")).write_text(json.dumps(rows))
if __name__=="__main__":
    if sys.argv[1]=="--proof":proof(sys.argv[2])
    else:main(int(sys.argv[1]))

