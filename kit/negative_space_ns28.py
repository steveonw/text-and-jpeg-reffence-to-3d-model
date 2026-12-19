"""Fixed-mask line-aware RGB fitting and evaluation, not geometry recovery."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from negative_space_ns27 import require,protect_extrema

LUMA=np.array([.2126,.7152,.0722])

def pair_indices(mask,step=2):
    m=np.asarray(mask)
    require(m.ndim==2 and m.dtype==np.bool_ and type(step) is int and 1<=step<=4,'bad mask or step')
    h,w=m.shape
    if min(h,w)<=step:return np.empty((0,2),np.int64)
    idx=np.arange(m.size).reshape(m.shape)
    hor=np.logical_and.reduce([m[:,j:w-step+j] for j in range(step+1)])
    ver=np.logical_and.reduce([m[j:h-step+j,:] for j in range(step+1)])
    return np.concatenate((np.column_stack((idx[:,:-step][hor],idx[:,step:][hor])),
                           np.column_stack((idx[:-step,:][ver],idx[step:,:][ver]))))

def line_metrics(reference,candidate,mask,step=2,line_min=12.,quiet_max=3.):
    r,c,m=map(np.asarray,(reference,candidate,mask))
    require(r.dtype==c.dtype==np.uint8 and r.shape==c.shape==(*m.shape,3) and m.dtype==np.bool_ and m.ndim==2,'matching RGB and boolean mask required')
    require(0<=quiet_max<line_min<=255,'invalid contrast thresholds')
    p=pair_indices(m,step)
    y=r.reshape(-1,3)@LUMA; z=c.reshape(-1,3)@LUMA
    a=y[p[:,1]]-y[p[:,0]];b=z[p[:,1]]-z[p[:,0]]
    line=np.abs(a)>=line_min;quiet=np.abs(a)<=quiet_max
    def stat(v):
        return [int(len(v)),float(v.sum(dtype=float))]
    return {'rgb':stat(np.abs(c[m].astype(float)-r[m]).mean(1)),
            'line':stat(np.abs(b-a)[line]),
            'quiet':stat(np.maximum(0,np.abs(b)-np.abs(a))[quiet]),
            'line_sign':stat((np.sign(a[line])!=np.sign(b[line])).astype(float))}

def aggregate(rows):
    require(bool(rows),'no evaluation rows')
    keys=('rgb','line','quiet','line_sign')
    out={}
    for k in keys:
        n=0;total=0.
        for row in rows:
            cnt,s=row[k]
            require(type(cnt) is int and cnt>=0 and np.isfinite(s) and 0<=s<=510*cnt+1e-8,'bad metric totals')
            n+=cnt;total+=s
        out[k]={'count':n,'mean':total/n if n else None}
    return out

def compare_metrics(base,candidate):
    require(base.keys()==candidate.keys() and bool(base),'view mismatch')
    for k in base:
        for metric in ('rgb','line','quiet','line_sign'):
            require(base[k][metric][0]==candidate[k][metric][0],'evaluation support changed')
    b=aggregate(list(base.values()));c=aggregate(list(candidate.values()))
    result={}
    for k in ('rgb','line','quiet','line_sign'):
        a,z=b[k]['mean'],c[k]['mean']
        diffs=[candidate[v][k][1]/candidate[v][k][0]-base[v][k][1]/base[v][k][0] for v in base if base[v][k][0]]
        result[k]={'count':b[k]['count'],'base':a,'candidate':z,'delta':z-a if a is not None else None,
                   'gain':(a-z)/a if a is not None and a>1e-9 else None,
                   'worst_view_regression':max(diffs) if diffs else None}
    return result

def fit_line_colors(original,ids,bary,target,weight,editable,pairs,*,ridge=.35,edge_boost=0.,line_strength=1.,blend=1.):
    """Fit point RGB residuals plus signed RGB contrast across nominated pairs.
    Pairs index visible-source observations, not unknown target depth.
    """
    c,i,b,t,w,p=map(np.asarray,(original,ids,bary,target,weight,pairs))
    require(c.ndim==2 and c.shape[1]==3 and c.dtype==np.uint8,'bad source')
    s=protect_extrema(c,editable)
    require(i.ndim==2 and i.shape[1]==3 and i.dtype.kind in 'iu' and np.all((i>=0)&(i<len(c))),'bad vertex IDs')
    require(b.shape==i.shape and t.shape==i.shape and w.shape==(len(i),),'bad sample shape')
    require(all(np.isfinite(x).all() for x in (b,t,w)) and np.all(b>=-1.1e-5) and np.allclose(b.sum(1),1,atol=3e-5) and np.all((t>=0)&(t<=255)) and np.all(w>=0),'bad samples')
    require(p.ndim==2 and p.shape[1]==2 and p.dtype.kind in 'iu' and np.all((p>=0)&(p<len(i))) and np.all(p[:,0]!=p[:,1]),'bad contrast pairs')
    require(np.isfinite([ridge,edge_boost,line_strength,blend]).all() and .05<=ridge<=2 and 0<=edge_boost<=5 and 0<=line_strength<=5 and 0<=blend<=1,'bad recipe')
    b=np.maximum(b.astype(float),0);b/=b.sum(1)[:,None]
    w=w.astype(float).copy()
    contrast=np.abs((t[p[:,1]]-t[p[:,0]])@LUMA) if t.dtype.kind=='f' else np.abs((t[p[:,1]].astype(float)-t[p[:,0]].astype(float))@LUMA)
    edge=np.zeros(len(i),float)
    np.maximum.at(edge,p[:,0],np.clip(contrast/40,0,1));np.maximum.at(edge,p[:,1],np.clip(contrast/40,0,1))
    w*=1+edge_boost*edge
    valid=s[i]&(b>0)&(w[:,None]>0)
    support=np.unique(i[valid])
    if not len(support):return c.copy()
    mapped=np.full(len(c),-1,np.int64);mapped[support]=np.arange(len(support))
    row,col=np.where(valid)
    a=coo_matrix((b[row,col],(row,mapped[i[row,col]])),shape=(len(i),len(support))).tocsr()
    residual=t.astype(float)-np.sum(b[:,:,None]*c[i],axis=1)
    mass=np.asarray(a.T@w).ravel()
    lhs=a.T@a.multiply(w[:,None])+diags(ridge*mass)
    rhs=a.T@(w[:,None]*residual)
    if line_strength and len(p):
        d=a[p[:,1]]-a[p[:,0]]
        pw=line_strength*np.minimum(w[p[:,0]],w[p[:,1]])*np.clip(contrast/40,0,1)
        dr=residual[p[:,1]]-residual[p[:,0]]
        lhs=lhs+d.T@d.multiply(pw[:,None])
        rhs=rhs+d.T@(pw[:,None]*dr)
    delta=spsolve(lhs.tocsc(),rhs)
    require(np.isfinite(delta).all(),'nonfinite fit')
    out=c.copy();out[support]=np.clip(np.rint(c[support].astype(float)+blend*delta),c.min(0),c.max(0)).astype(np.uint8)
    return out
