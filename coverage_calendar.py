"""Translate sealed market labels into ordered pairs with actual nominal date intersections."""
import calendar
import datetime as dt
from collections import defaultdict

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


