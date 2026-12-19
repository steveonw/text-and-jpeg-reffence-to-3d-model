"""Read-only illumination consistency on registered source-surface samples.

Inputs are linear radiances, not JPEG values. A calibrated independent material
witness can corroborate an effective-albedo hypothesis, never authorize a change.
"""
from dataclasses import dataclass
import numpy as np

UNAVAILABLE, INSUFFICIENT_LIGHT, STABLE, DIFFUSE_CANDIDATE, LOW_RESPONSE, HIGH_RESPONSE, MIXED_RESPONSE, UNCERTIFIED = range(8)
NONE, CORROBORATED, CONTRADICTED = range(3)
NAMES = ['unavailable','insufficient_light','stable','diffuse_candidate','low_response','high_response','mixed_response','uncertified']
WITNESSES = ['none','corroborated','contradicted']

@dataclass(frozen=True)
class Gates:
    min_observations: int=4
    min_singular_value: float=.20
    min_irradiance_span: float=.12
    residual_tolerance: float=.018
    material_delta: float=.12
    witness_tolerance: float=.045
    ambient: float=.12
    diffuse: float=.83

def unit(x):
    x=np.asarray(x,dtype=float)
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or (n<=0).any(): raise ValueError('invalid direction')
    return x/n

def classify(normals, source_albedo, lights, radiance, valid, witness, witness_valid, certified, gates=Gates()):
    normals=np.asarray(normals,float); source_albedo=np.asarray(source_albedo,float)
    lights=unit(lights); radiance=np.asarray(radiance,float); valid=np.asarray(valid)
    witness=np.asarray(witness,float); witness_valid=np.asarray(witness_valid)
    if normals.ndim!=2 or normals.shape[1]!=3 or lights.ndim!=2 or lights.shape[1]!=3: raise ValueError('direction shape')
    n=len(normals); k=len(lights)
    if source_albedo.shape!=(n,) or radiance.shape!=(k,n) or valid.shape!=(k,n) or witness.shape!=(n,) or witness_valid.shape!=(n,): raise ValueError('sample shape')
    if valid.dtype!=bool or witness_valid.dtype!=bool: raise ValueError('masks must be boolean')
    if not np.isfinite(source_albedo).all() or ((source_albedo<0)|(source_albedo>1)).any(): raise ValueError('source albedo')
    if not np.isfinite(radiance[valid]).all() or (radiance[valid]<0).any(): raise ValueError('valid radiance')
    if not np.isfinite(witness[witness_valid]).all() or ((witness[witness_valid]<0)|(witness[witness_valid]>1)).any(): raise ValueError('valid witness')
    if not isinstance(certified,(bool,np.bool_)): raise ValueError('certification must be boolean')
    if not (0<gates.ambient<=1 and 0<gates.diffuse<=1 and gates.min_observations>=3 and gates.min_singular_value>0 and gates.min_irradiance_span>0 and gates.residual_tolerance>0 and gates.material_delta>0 and gates.witness_tolerance>0): raise ValueError('invalid gates')
    normals=unit(normals)
    irr=gates.ambient+gates.diffuse*np.maximum(lights@normals.T,0)
    state=np.full(n,UNAVAILABLE,np.uint8); ws=np.zeros(n,np.uint8)
    fit=np.full(n,np.nan); naive=np.full(n,np.nan); max_res=np.full(n,np.nan); span=np.zeros(n)
    # Cache per-availability physical lighting rank; repeat directions cannot manufacture support.
    rank_cache={}
    for j in range(n):
        m=valid[:,j]; count=int(m.sum())
        if not count: continue
        q=irr[m,j]; y=radiance[m,j]; naive[j]=np.clip(np.median(y/q),0,1)
        span[j]=float(np.ptp(q))
        if not certified: state[j]=UNCERTIFIED; continue
        if count<gates.min_observations: continue
        key=m.tobytes()
        if key not in rank_cache:
            lm=lights[m]
            distinct=len(np.unique(np.round(lm,9),axis=0))
            rank_cache[key]=distinct>=gates.min_observations and np.linalg.svd(lm,compute_uv=False)[-1]>=gates.min_singular_value
        if not rank_cache[key] or span[j]<gates.min_irradiance_span:
            state[j]=INSUFFICIENT_LIGHT; continue
        a=float(np.dot(q,y)/np.dot(q,q)); fit[j]=a
        residual=y-a*q; max_res[j]=np.max(np.abs(residual))
        if 0<=a<=1 and max_res[j]<=gates.residual_tolerance:
            if abs(a-source_albedo[j])<gates.material_delta:
                state[j]=STABLE
            else:
                state[j]=DIFFUSE_CANDIDATE
                if witness_valid[j]:
                    ws[j]=CORROBORATED if abs(a-witness[j])<=gates.witness_tolerance else CONTRADICTED
        else:
            # Compare to the unchanged source. These are response signs,
            # not semantic labels for shadow, specularity or geometric defects.
            delta=y-source_albedo[j]*q
            neg=(delta<-gates.residual_tolerance).any(); pos=(delta>gates.residual_tolerance).any()
            state[j]=MIXED_RESPONSE if neg and pos else LOW_RESPONSE if neg else HIGH_RESPONSE if pos else MIXED_RESPONSE
    candidate=state==DIFFUSE_CANDIDATE
    return dict(state=state,witness_state=ws,effective_albedo=fit,naive_albedo=naive,max_residual=max_res,irradiance_span=span,
                preview_albedo=np.where(candidate & (ws!=CONTRADICTED),fit,source_albedo),
                corroborated_albedo=np.where(candidate & (ws==CORROBORATED),fit,source_albedo))
