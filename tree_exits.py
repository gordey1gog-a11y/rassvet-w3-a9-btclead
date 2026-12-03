"""Indexed first-passage queries for causal second-bar exits across a contiguous tape."""
import numpy as np
from numba import njit

@njit(cache=True)
def make_tree(x):
    size=1
    while size<len(x):size*=2
    tree=np.full(2*size,-np.inf)
    for i in range(len(x)):
        if np.isfinite(x[i]):tree[size+i]=x[i]
    for j in range(size-1,0,-1):tree[j]=max(tree[j*2],tree[2*j+1])
    return tree

@njit(cache=True)
def first_at_least(tree,start,threshold,n):
    if start>=n or not np.isfinite(threshold):return n
    size=len(tree)//2;at=size+max(0,start)
    while True:
        while at%2==0:at//=2
        if tree[at]>=threshold:
            while at<size:
                at*=2
                if tree[at]<threshold:at+=1
            return min(n,at-size)
        at+=1
        if (at&-at)==at:return n

@njit(cache=True)
def max_between(tree,start,end):
    if end<start:return -np.inf
    size=len(tree)//2;l=start+size;r=end+1+size;val=-np.inf
    while l<r:
        if l%2:val=max(val,tree[l]);l+=1
        if r%2:r-=1;val=max(val,tree[r])
        l//=2;r//=2
    return val

@njit(cache=True)
def exits_for(t,op,close,hi,neglo,leader_up,leader_down,base,lendes,flow_events,
              row,et,ep,side,origin,opposite,seal_time,prior_mfe=0.,prior_mae=0.,carried=False,next_open_ts=-1,next_open_px=np.nan,active=33554431):
    n=len(t)
    tm=np.full(25,-1,np.int64);xp=np.full(25,np.nan);rr=np.full(25,0,np.int8)
    mfe=np.zeros(25);mae=np.zeros(25)
    endrow=np.full(25,n,np.int64)
    if side==1:
        fav=hi;bad=neglo;leadbad=leader_down
    else:
        fav=neglo;bad=hi;leadbad=leader_up
    # Positive x means progress in the trade's direction in signed-price space.
    anchor=side*ep
    first=0 if carried else row+(1 if et>t[row] else 0)
    signal_floor=((t[0]//86400000)*86400 if carried else et//1000)-base
    thesis=first_at_least(leadbad,signal_floor,-side*origin,lendes)
    thesis_open=n if thesis==lendes else np.searchsorted(t,(base+thesis+1)*1000)
    flip=n if opposite<0 else np.searchsorted(t,max((opposite+1)*1000,et+1))
    if flip<n:
        tm[3]=t[flip];xp[3]=op[flip];endrow[3]=flip;rr[3]=1
    elif opposite>=0 and next_open_ts>max(et,(opposite*1000+999)):
        tm[3]=next_open_ts;xp[3]=next_open_px;rr[3]=1
    # A flow observation at the close of the entry second is eligible only after a strictly earlier fill.
    earliest_flow=0 if carried else row+int(et>=t[row]//1000*1000+999)
    p=np.searchsorted(flow_events,earliest_flow)
    if p<len(flow_events):
        j=flow_events[p]+1
        if j<n:tm[4]=t[j];xp[4]=op[j];endrow[4]=j;rr[4]=5
        elif next_open_ts>0:tm[4]=next_open_ts;xp[4]=next_open_px;rr[4]=5
    for gidx,back in enumerate((.25,.4,.6)):
        if not (active & (1<<gidx)):continue
        peak=max(anchor+ep*prior_mfe/10000,side*close[row]) if first>row else anchor+ep*prior_mfe/10000
        j=first
        while j<thesis_open and j<n:
            up=first_at_least(fav,j,np.nextafter(peak,np.inf),n)
            floor=anchor+(peak-anchor)*(1-back)
            hit=first_at_least(bad,j,-floor,n) if peak>anchor else n
            if hit<=up and hit<thesis_open:
                j=hit
                stop=side*floor;gap=side*(op[j]-stop)<=0
                tm[gidx]=t[j] if gap else (t[j]//1000)*1000+999
                xp[gidx]=op[j] if gap else stop;rr[gidx]=2;endrow[gidx]=j
                break
            if up>=thesis_open or up>=n:break
            peak=fav[len(fav)//2+up];j=up+1
        if tm[gidx]<0 and thesis_open<n:
            tm[gidx]=t[thesis_open];xp[gidx]=op[thesis_open];rr[gidx]=4;endrow[gidx]=thesis_open
        elif tm[gidx]<0 and thesis<lendes and next_open_ts>(base+thesis)*1000+999:
            tm[gidx]=next_open_ts;xp[gidx]=next_open_px;rr[gidx]=4
    for ti,thresh in enumerate((30.,50.,100.,200.)):
        if not (active & (0x11111<<(5+ti))):continue
        activation=first_at_least(fav,first,anchor+ep*thresh/10000,n)
        if first>row and side*(close[row]/ep-1)*10000>=thresh:activation=row
        if carried and prior_mfe>=thresh:activation=-1
        for xi,x in enumerate((16.,20.,30.,50.,100.)):
            k=5+xi*4+ti
            if not (active & (1<<k)):continue
            floor=anchor+ep*x/10000
            hit=first_at_least(bad,activation+1,-floor,n)
            if hit<flip:
                stop=side*floor;gap=side*(op[hit]-stop)<=0
                tm[k]=t[hit] if gap else (t[hit]//1000)*1000+999
                xp[k]=op[hit] if gap else stop;rr[k]=3;endrow[k]=hit
            elif flip<n:
                tm[k]=t[flip];xp[k]=op[flip];rr[k]=1;endrow[k]=flip
            elif tm[3]>=0:
                tm[k]=tm[3];xp[k]=xp[3];rr[k]=1
    for k in range(25):
        if not (active & (1<<k)):continue
        if tm[k]<0 and seal_time>=et:
            tm[k]=seal_time;xp[k]=close[-1];rr[k]=6;endrow[k]=n
        end=endrow[k]-1
        fill=anchor if tm[k]<0 else side*xp[k]
        high=max(anchor+ep*prior_mfe/10000,fill,max_between(fav,first,end))
        low=min(anchor+ep*prior_mae/10000,fill,-max_between(bad,first,end))
        if endrow[k]<n and tm[k]>t[endrow[k]]:
            high=max(high,side*op[endrow[k]]);low=min(low,side*op[endrow[k]])
        if first>row:high=max(high,side*close[row]);low=min(low,side*close[row])
        mfe[k]=(high-anchor)/ep*10000;mae[k]=(low-anchor)/ep*10000
    return tm,xp,rr,mfe,mae

@njit(cache=True)
def replay_events(t,op,cl,hi,neglo,lu,ld,base,lendes,flowup,flowdown,sec,side,orig,opp,
                  rows,ets,eps,slips,valid,free,seal,next_open_ts=-1,next_open_px=np.nan):
    # One row emitted per completed position, only when that position can truly be opened.
    output=np.empty((len(sec)*25,12),np.float64);kout=0;pending=np.full((25,3),-1.,np.float64)
    for i in range(len(sec)):
        if not valid[i]:continue
        active=0
        for k in range(25):
            if free[k]<ets[i]:active|=1<<k
        if not active:continue
        tm,xp,rr,mfe,mae=exits_for(t,op,cl,hi,neglo,lu,ld,base,lendes,
                flowdown if side[i]>0 else flowup,rows[i],ets[i],eps[i],side[i],orig[i],opp[i],seal,0.,0.,False,next_open_ts,next_open_px,active)
        for k in range(25):
            if free[k]>=ets[i]:continue
            if tm[k]<0:
                pending[k,0]=i;pending[k,1]=mfe[k];pending[k,2]=mae[k];free[k]=9223372036854775807;continue
            output[kout,0]=k;output[kout,1]=sec[i];output[kout,2]=ets[i];output[kout,3]=tm[k]
            output[kout,4]=side[i];output[kout,5]=eps[i];output[kout,6]=xp[k]
            output[kout,7]=side[i]*(xp[k]/eps[i]-1)*10000;output[kout,8]=slips[i]
            output[kout,9]=rr[k];output[kout,10]=mfe[k];output[kout,11]=mae[k]
            kout+=1;free[k]=tm[k]
    return output[:kout].copy(),pending

