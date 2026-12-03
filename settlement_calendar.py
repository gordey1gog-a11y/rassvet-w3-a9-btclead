"""Identify missing interior settlements from the venue's timestamp and interval columns."""
import numpy as np
def missing_between(ts,hours):
    times=np.asarray(ts,dtype=np.int64)
    hours=np.asarray(hours,dtype=float)
    if len(times)!=len(hours):raise ValueError("Funding interval mismatch")
    gaps=[]
    for i in range(1,len(times)):
        # funding_interval_hours ends at this observation; minor venue timestamp jitter is permitted.
        if not np.isfinite(hours[i]) or hours[i]<=0:continue
        interval=round(hours[i]*3600000)
        if not interval:continue
        nominal=round(times[i]/60000)*60000-interval
        while nominal-times[i-1]>60000:
            gaps.append(nominal)
            nominal-=interval
    return sorted(set(gaps))

