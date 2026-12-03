"""Execution logs for the continuous fixed-horizon reference policies on the same entry tape."""
import numpy as np
from numba import njit
@njit(cache=True)
def evaluate(sec,side,ix,et,ep,slip,all_t,all_open,all_hi,all_lo,all_close,all_last,free,seal):
    out=np.empty((len(ix)*4,12),np.float64);n=0;pending=np.full((4,4),-1.,np.float64)
    for z in range(len(ix)):
        row=ix[z]
        for k,hold in enumerate((1,4,16,64)):
            if et[z]<=free[k]:continue
            due=(et[z]//1000+hold)*1000;j=np.searchsorted(all_t,due)
            if j<len(all_t):
                xt=all_t[j];xp=all_open[j];reason=1
            elif seal>=0:
                xt=seal;xp=all_close[-1];reason=6
            else:
                pending[k,0]=z;pending[k,1]=due;free[k]=9223372036854775807
                xt=-1;xp=ep[z];reason=0
            gain=side[z]*(xp/ep[z]-1)*10000
            high=max(0.,gain);low=min(0.,gain)
            for b in range(row,min(j,len(all_t))):
                if b==row and et[z]>all_t[b]:
                    a=side[z]*(all_close[b]/ep[z]-1)*10000;high=max(high,a);low=min(low,a)
                else:
                    a=side[z]*(all_hi[b]/ep[z]-1)*10000;bdown=side[z]*(all_lo[b]/ep[z]-1)*10000
                    high=max(high,a,bdown);low=min(low,a,bdown)
            if xt<0:
                pending[k,2]=high;pending[k,3]=low
                continue
            out[n,0]=25+k;out[n,1]=sec[z];out[n,2]=et[z];out[n,3]=xt
            out[n,4]=side[z];out[n,5]=ep[z];out[n,6]=xp;out[n,7]=gain
            out[n,8]=slip[z];out[n,9]=reason;out[n,10]=high;out[n,11]=low
            free[k]=xt;n+=1
    return out[:n].copy(),pending

