"""Conservative cross-axis surface-anchored contrast evidence.

Caller supplies reference contrast samples under registration perturbations and
source-visibility / target foreground state. No target depth or material labels.
Persistent appearance is not intrinsic paint, a groove, or repair permission.
"""
from dataclasses import dataclass
import numpy as np
from negative_space_ns25 import axis_groups

@dataclass(frozen=True)
class Evidence:
    # samples V x A x K x 3 x 3: view, anchor, perturbation, left/center/right, RGB
    rgb: np.ndarray
    visible: np.ndarray  # V x A x K x 3: source visibility (NOT target range)
    available: np.ndarray # matching shape: reference availability
    foreground: np.ndarray # matching shape: target silhouette hypothesis

LUMA=np.array([.2126,.7152,.0722])
UNKNOWN=0;QUIET=1;DARK=2;BRIGHT=3;CONFLICT=4;BACKGROUND=5
UNRESOLVED=0;PERSIST_DARK=1;PERSIST_BRIGHT=2;NO_CONTRAST=3;SILHOUETTE=4
STATE_NAMES={UNKNOWN:'unknown',QUIET:'quiet',DARK:'dark',BRIGHT:'bright',CONFLICT:'conflict',BACKGROUND:'background_witness'}
DECISION_NAMES={UNRESOLVED:'unresolved',PERSIST_DARK:'persistent_dark_appearance',PERSIST_BRIGHT:'persistent_bright_appearance',NO_CONTRAST:'quiet_consensus',SILHOUETTE:'silhouette_witness_only'}

def _check(x,msg):
    if not x:raise ValueError(msg)

def classify(evidence,directions,lights,*,minimum_contrast=22.,quiet=10.,min_axes=3,min_lights=2,axis_tolerance_deg=.1):
    c=np.asarray(evidence.rgb)
    _check(c.ndim==5 and c.shape[-2:]==(3,3) and c.dtype==np.uint8 and c.shape[2]>=1 and c.shape[0]>=1 and c.shape[1]>=1,'RGB V,A,K,3,3 required')
    v,a,k,_,_=c.shape
    for m in (evidence.visible,evidence.available,evidence.foreground):
        _check(np.asarray(m).shape==(v,a,k,3) and np.asarray(m).dtype==np.bool_,'boolean sample masks required')
    d=np.asarray(directions,dtype=float)
    _check(d.shape==(v,3),'camera count mismatch')
    _check(len(lights)==v and all(type(n) is int and n>=0 for n in lights),'nonnegative integer light IDs required')
    _check(np.isfinite([minimum_contrast,quiet]).all() and 0<=quiet<minimum_contrast<=255 and type(min_axes) is int and min_axes>=2 and type(min_lights) is int and min_lights>=1,'invalid thresholds')
    groups=axis_groups(d,axis_tolerance_deg)
    usable=evidence.visible & evidence.available
    full=usable.all(-1)&evidence.foreground.all(-1)
    # A foreground disagreement is a silhouette witness, not proof of a hole depth.
    bg=(usable&~evidence.foreground).any(-1)
    # Two signed flank differences: both sides must support dark or bright center.
    y=c@LUMA
    left=y[...,0]-y[...,1];right=y[...,2]-y[...,1]
    sample=np.full((v,a,k),UNKNOWN,np.uint8)
    sample[full & (np.abs(left)<=quiet)&(np.abs(right)<=quiet)]=QUIET
    sample[full & (left>=minimum_contrast)&(right>=minimum_contrast)]=DARK
    sample[full & (left<=-minimum_contrast)&(right<=-minimum_contrast)]=BRIGHT
    sample[full & (sample==UNKNOWN)]=CONFLICT
    sample[bg]=BACKGROUND
    # All registration perturbations must support one state. A visible conflicting
    # perturbation blocks even if another view or duplicate would support the line.
    states=np.zeros((v,a),np.uint8)
    for state in (QUIET,DARK,BRIGHT,BACKGROUND):
        states[(sample==state).all(-1)]=state
    states[(sample!=UNKNOWN).any(-1)&(states==UNKNOWN)]=CONFLICT
    axis_states=np.zeros((len(groups),a),np.uint8)
    for j,g in enumerate(groups):
        s=states[g]
        for state in (QUIET,DARK,BRIGHT,BACKGROUND):
            hit=(s==state).any(0)&((s==state)|(s==UNKNOWN)).all(0)
            axis_states[j,hit]=state
        axis_states[j,(s!=UNKNOWN).any(0)&(axis_states[j]==UNKNOWN)]=CONFLICT
    decision=np.zeros(a,np.uint8);counts=np.zeros(a,np.int32);light_counts=np.zeros(a,np.int32)
    for state,code in ((DARK,PERSIST_DARK),(BRIGHT,PERSIST_BRIGHT),(QUIET,NO_CONTRAST),(BACKGROUND,SILHOUETTE)):
        n=(axis_states==state).sum(0);consistent=((axis_states==state)|(axis_states==UNKNOWN)).all(0)
        light=np.zeros(a,np.int32)
        for l in sorted(set(lights)):
            light+=(states[np.asarray(lights)==l]==state).any(0)
        # Foreground disagreement is retained as a witness even if other views
        # conflict, but a single ray is not elevated to persistent support.
        ok=consistent&(n>=min_axes)&(light>=min_lights)
        decision[ok]=code;counts[ok]=n[ok];light_counts[ok]=light[ok]
    # Retain silhouette evidence separately even where not enough to classify.
    return {'decision':decision,'states':states,'axis_states':axis_states,
            'groups':groups,'support_axes':counts,'support_lights':light_counts,
            'background_samples':bg.any((0,2)),
            'any_contrast':((sample==DARK)|(sample==BRIGHT)).any((0,2)),
            'authorized':False}

def proposal(evidence,result,source_rgb):
    """A bounded appearance hypothesis at accepted source anchors only.
    Median central RGB over agreeing views and perturbations, no geometry.
    """
    c=np.asarray(evidence.rgb);old=np.asarray(source_rgb)
    _check(old.shape==(c.shape[1],3) and old.dtype==np.uint8,'bad source RGB')
    states=result['states'];decision=result['decision']
    _check(result.get('authorized') is False and states.shape==c.shape[:2] and decision.shape==(c.shape[1],),'bad evidence result')
    out=old.copy()
    for code,state in ((PERSIST_DARK,DARK),(PERSIST_BRIGHT,BRIGHT)):
        for j in np.flatnonzero(decision==code):
            use=states[:,j]==state
            _check(use.any(),'missing supporting sample')
            out[j]=np.rint(np.median(c[use,j,:,1,:].reshape(-1,3),axis=0)).astype(np.uint8)
    return out
