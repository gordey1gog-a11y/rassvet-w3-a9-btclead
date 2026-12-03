"""Regression pins for boundary/close/stop errors that change H7 conclusions."""
import json
from pathlib import Path
import numpy as np
from tree_exits import make_tree,first_at_least,exits_for
def check():
    # Earliest crossing search with arbitrary start/end, including absent levels.
    rng=np.random.default_rng(20261203);v=rng.normal(size=127);tree=make_tree(v)
    tests=0
    for start in range(128):
        for th in (-4.,0.,1.,3.):
            valid=np.flatnonzero(v[start:]>=th);want=start+int(valid[0]) if len(valid) else len(v)
            assert first_at_least(tree,start,th,len(v))==want;tests+=1
    # Long: an opening print of 110 precedes the intrabar stop. Standing trail uses only the prior high 105.
    origin=80.;side=1.;price=100.
    t=np.array([1000,2000,3000,4000],dtype=np.int64)
    op=np.array([100.,103.,110.,104.]);hi=np.array([101.,105.,111.,105.])
    lo=np.array([100.,103.,102.,99.]);cl=np.array([101.,105.,103.,101.])
    leader=np.full(6,100.);flow=np.array([],np.int64)
    res=exits_for(t,op,cl,make_tree(hi),make_tree(-lo),make_tree(leader),make_tree(-leader),0,len(leader),
        flow,0,1000,price,side,origin,-1,-1)
    assert abs(res[1][0]-103.75)<1e-8 and res[0][0]==3999 and res[3][0]>=999.99999
    # BE activation on day A must support a gap fill on day B with carried original entry price.
    nxt=np.array([86400001,86401000],dtype=np.int64);o=np.array([100.02,101.]);h=o+.01;l=o-.01;c=o.copy()
    b=exits_for(nxt,o,c,make_tree(h),make_tree(-l),make_tree(leader),make_tree(-leader),86400,len(leader),
       flow,0,1000,100.,1,origin,-1,-1,60.,-12.,True,-1,np.nan)
    assert b[0][5]==nxt[0] and abs(b[1][5]-100.02)<1e-7
    # No flip or breached threshold yet; a gap-free date boundary keeps it open.
    assert b[0][3]==-1
    for k in range(25):
        masked=exits_for(nxt,o,c,make_tree(h),make_tree(-l),make_tree(leader),make_tree(-leader),86400,len(leader),
            flow,0,1000,100.,1,origin,-1,-1,60.,-12.,True,-1,np.nan,1<<k)
        assert all(np.isclose(a[k],b0[k],equal_nan=True) for a,b0 in zip(masked,b))
    # The first eligible print after the final opposite close can be in the next UTC day.
    a=exits_for(t,op,cl,make_tree(hi),make_tree(-lo),make_tree(leader),make_tree(-leader),0,len(leader),
       flow,0,1000,100.,1,origin,4,-1,0.,0.,False,5000,102.)
    assert a[0][3]==5000 and a[1][3]==102.
    flow_at_entry=np.array([0],np.int64)
    flow_exit=exits_for(t,op,cl,make_tree(hi),make_tree(-lo),make_tree(leader),make_tree(-leader),0,len(leader),
        flow_at_entry,0,1000,100.,1,origin,-1,-1)
    assert flow_exit[0][4]==t[1]
    from stream_paths import opposite_after_entry
    seconds=np.array([0,1,3,7,9],dtype=np.int64)
    sides=np.array([1,-1,-1,1,-1])
    entries=np.array([3500,3999,7999,10000,11000],dtype=np.int64)
    assert opposite_after_entry(seconds,sides,entries).tolist()==[3,7,-1,-1,-1]
    return dict(first_passage_queries=tests,opening_print_MFE=True,cross_day_breakeven=True,unclosed_flip_carried=True,next_day_flip_fill=True,entry_second_flow_next_open=True,opposite_strictly_after_entry=True)
if __name__=="__main__":
    print(json.dumps(check()))

