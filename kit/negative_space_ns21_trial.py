"""Anonymous synthetic axial plates -> frozen read-only rim candidates -> score.
Masks are analytic orthographic silhouettes. Grayscale cues are scripted,
not estimated lighting or real photography. Truth IDs are scoring-only.
"""
import argparse,json,tempfile
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from negative_space_ns11 import load,sha
from negative_space_ns12 import canonical,digest,need
from negative_space_ns16_trial import paths,freeze,checkfreeze
from negative_space_ns20_trial import fixture,mesh_glb
from negative_space_ns21 import packet,grid,discover,verify,BG,FG,UNKNOWN

FAMILIES=('rect_through','oval_through','dense_through','pocket','paint','shadow','solid','hidden_cavity',
          'shared_false_mask','one_false_mask','unknown_upper','unknown_lower','unknown_away','shifted_mask',
          'edge_notch','cropped','tiny','coarse','mismatched_rim','obstructed_prism','protected_halo',
          'existing_gap','two_openings','noise','low_contrast')
# Identical source, view geometry and pixel bytes for matched controls.
COMMON={'pocket':'rect_through','paint':'rect_through','shadow':'rect_through','solid':'rect_through',
        'hidden_cavity':'rect_through','shared_false_mask':'rect_through','one_false_mask':'rect_through',
        'unknown_upper':'rect_through','unknown_lower':'rect_through','unknown_away':'rect_through','shifted_mask':'rect_through',
        'edge_notch':'rect_through','cropped':'rect_through','tiny':'rect_through','coarse':'rect_through','existing_gap':'rect_through',
        'two_openings':'rect_through','noise':'rect_through','low_contrast':'rect_through'}
BASE={'rect_through':'through','oval_through':'oval_through','dense_through':'dense_through',
      'mismatched_rim':'mismatch','obstructed_prism':'obstacle','protected_halo':'protected_halo'}

def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):
    with Path(p).open('xb') as f:f.write(canonical(x)+b'\n')

def load_bytes(raw):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"source.glb";p.write_bytes(raw);return load(p)

def plates(family,seed,replica=0):
    core=COMMON.get(family,family)
    raw,prior,t=fixture(BASE[core],seed,dense_n=175 if replica==0 else 370)
    s=load_bytes(raw);q=(s.positions-prior['origin'])@np.array(prior['basis'])/prior['scale']
    ul=np.array(t['upper_loop']);ll=np.array(t['lower_loop'])
    truth_pairs=[dict(upper_faces=prior['upper_faces'],lower_faces=prior['lower_faces'])]
    polygons=[q[ul,:2]]
    if family=='two_openings':
        # Two separate 2x2 tiles from the pre-existing 9x9 analytic lattice.
        # Recover grid coordinates only in the fixture generator, not discovery.
        def lattice(v):
            v=np.sort(v);return np.array([c.mean() for c in np.split(v,np.flatnonzero(np.diff(v)>1e-4)+1)])
        xs=lattice(q[:,0]);ys=lattice(q[:,1])
        need(len(xs)==len(ys)==9,'fixture grid')
        tri=q[s.faces];c=tri.mean(1);n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]
        polygons=[];truth_pairs=[]
        for i,j in ((1,1),(5,5)):
            a,b=xs[i],xs[i+2];d,e=ys[j],ys[j+2]
            m=(c[:,0]>a)&(c[:,0]<b)&(c[:,1]>d)&(c[:,1]<e)
            truth_pairs.append(dict(upper_faces=np.flatnonzero(m&(n>0)).tolist(),lower_faces=np.flatnonzero(m&(n<0)).tolist()))
            polygons.append(np.array([[a,d],[b,d],[b,e],[a,e]]))
    if family=='existing_gap':
        walls=[]
        for a,b,c,d in zip(ul,np.roll(ul,-1),ll,np.roll(ll,-1)):walls.extend(((a,b,d),(a,d,c)))
        kept=np.setdiff1d(np.arange(len(s.faces)),prior['upper_faces']+prior['lower_faces'])
        f=np.r_[s.faces[kept],walls];raw=mesh_glb(s.positions,f);s=load_bytes(raw)
    n=128;viewport=[-2.35,-2.35,2.35,2.35]
    if family=='dense_through':viewport=[-2.65,-2.65,2.65,2.65]
    if family=='coarse':n=12
    if family=='cropped':viewport=[0.,-2.35,2.35,2.35]
    x,y=grid(dict(shape=[n,n],viewport=viewport));xx,yy=np.meshgrid(x,y);xy=np.c_[xx.ravel(),yy.ravel()]
    # Independent target silhouette using convex outer footprint and analytic
    # opening polygons. Axial projected through interior is clear; a blind
    # pocket has a floor and remains foreground. No candidate raster used.
    def contains(poly):
        # Independent ordinary even/odd ray crossing, not discovery's
        # triangle raster or convex half-plane test.
        mask=np.zeros(len(xy),bool);X,Y=xy.T
        for a,b in zip(poly,np.roll(poly,-1,axis=0)):
            if abs(b[1]-a[1])<1e-14:continue
            mask^=((a[1]>Y)!=(b[1]>Y))&(X<(b[0]-a[0])*(Y-a[1])/(b[1]-a[1])+a[0])
        return mask.reshape(n,n)
    hull=ConvexHull(q[:,:2]);outline=contains(q[hull.vertices,:2])
    hole=np.logical_or.reduce([contains(poly) for poly in polygons])
    upper=outline.astype(np.uint8);lower=upper.copy();gray=np.where(outline,185,220).astype(np.uint8)
    mode='none';intent='none'
    if family in ('rect_through','oval_through','dense_through','unknown_upper','unknown_lower','unknown_away','coarse','cropped','two_openings','existing_gap'):
        upper[hole]=BG;lower[hole]=BG;gray[hole]=220;intent='through';mode='background'
    elif family in ('pocket','paint','shadow','low_contrast'):
        gray[hole]=42 if family!='low_contrast' else 160
        intent='pocket' if family in ('pocket','low_contrast') else 'none';mode='appearance'
    elif family in ('shared_false_mask','one_false_mask','mismatched_rim','obstructed_prism','protected_halo'):
        upper[hole]=BG;gray[hole]=220
        if family!='one_false_mask':lower[hole]=BG
        mode='background'
    elif family=='shifted_mask':
        h=contains(polygons[0]+[.29,.16]);upper[h]=BG;lower[h]=BG;gray[h]=220;mode='background'
    elif family=='edge_notch':
        h=outline&(xx>-.08)&(abs(yy)<.28);upper[h]=BG;lower[h]=BG;mode='background'
    elif family=='tiny':
        h=(abs(xx)<.035)&(abs(yy)<.035);upper[h]=BG;lower[h]=BG;mode='background'
    elif family=='noise':
        # More than component budget, spaced single-pixel disagreements.
        for i in range(35,91,9):
            for j in range(35,91,9):upper[i,j]=BG;lower[i,j]=BG
    if family=='unknown_upper':upper[hole]=UNKNOWN
    if family=='unknown_lower':lower[hole]=UNKNOWN
    if family=='unknown_away':upper[3:5,3:5]=UNKNOWN
    protected=prior['protected_faces'] if family=='protected_halo' else []
    b=lower[:,::-1].copy()
    p=packet(s,prior['origin'],prior['basis'],prior['scale'],viewport,upper,b,gray,'axial-pair',protected)
    t=dict(family=family,intent=intent,mode=mode,expected_pairs=truth_pairs if intent!='none' and family!='existing_gap' else [],
           latent_hidden=family=='hidden_cavity')
    return raw,p,upper,b,gray,t

def public(root,tag):
    d=root/'public'/tag;s=load(d/'source.glb');p=read(d/'packet.json')
    with np.load(d/'plates.npz',allow_pickle=False) as z:
        need(set(z.files)=={'upper','lower_native','gray'},'plate inventory')
        return s,p,z['upper'],z['lower_native'],z['gray']

def score(root,pins,replay=True):
    for k in ('public','private','predictions'):
        checkfreeze(root,k+'-freeze.json',pins[k])
        need(set(read(root/(k+'-freeze.json'))['files'])==set(str(p.relative_to(root)) for p in paths(root,k)),k+' inventory')
    rows=[];groups={}
    for t in read(root/'private'/'key.json'):
        tag=t['id'];s,p,a,b,g=public(root,tag);r=read(root/'predictions'/f'{tag}.json')
        if replay:verify(s,p,a,b,g,r,r['sha256'])
        need(r['source_sha256']==s.source_sha256 and not r['authorized'] and r['target_depth'] is None and r['preview_count']==0,'read only')
        c=[x for x in r['components'] if x['interface'] is not None];truth=t['expected_pairs']
        def sim(c,z):
            k=c['interface'];scores=[]
            for name in ('upper_faces','lower_faces'):
                v=set(k[name]);w=set(z[name]);scores.append(len(v&w)/len(v|w))
            return min(scores)
        pair_ious=[max((sim(x,z) for x in c),default=0.) for z in truth]
        exact=sum(v==1 for v in pair_ious)
        rows.append(dict(id=tag,family=t['family'],replica=t['replica'],source_faces=len(s.faces),intent=t['intent'],status=r['status'],
            components=r['components_detected'],candidates=len(c),background_candidates=sum(x['kind']=='background_supported_candidate' for x in c),
            appearance_candidates=sum(x['kind']=='appearance_only' for x in c),expected_pairs=len(truth),exact_pairs=exact,pair_iou=pair_ious,
            cue_rim_iou=[x['interface']['component_rim_iou'] for x in c],reasons=[x['reason'] for x in r['components'] if x['interface'] is None],
            preview_count=r['preview_count'],authorized=r['authorized']))
        key=digest([s.source_sha256,p]);groups.setdefault(key,[]).append((tag,r['sha256']))
    identical=[v for v in groups.values() if len(v)>1]
    need(all(len(set(x[1] for x in v))==1 for v in identical),'identical input unequal decision')
    return dict(schema='ns21-score-v1',cases=len(rows),rows=rows,identical_input_groups=[len(v) for v in identical],
        totals={k:sum(r[k] for r in rows) for k in ('candidates','background_candidates','appearance_candidates','expected_pairs','exact_pairs','preview_count')},
        max_source_faces=max(r['source_faces'] for r in rows),authorized_count=sum(r['authorized'] for r in rows))

def run(root,seed,count):
    root.mkdir(parents=True,exist_ok=False)
    for k in ('public','private','predictions'):(root/k).mkdir()
    key=[];anon=[]
    for j in range(count):
        for family in FAMILIES:
            core=COMMON.get(family,family);tag=digest([seed,j,family,'ns21'])[:16]
            raw,p,a,b,g,t=plates(family,seed+j*1000+FAMILIES.index(core)*17,j)
            d=root/'public'/tag;d.mkdir();(d/'source.glb').write_bytes(raw);write(d/'packet.json',p)
            with (d/'plates.npz').open('xb') as f:np.savez_compressed(f,upper=a,lower_native=b,gray=g)
            anon.append(tag);key.append(t|dict(id=tag,replica=j))
    # Hash-sort anonymous evaluation order; no family labels in public packets.
    write(root/'public'/'manifest.json',sorted(anon));write(root/'private'/'key.json',key)
    pins={k:freeze(root,paths(root,k),k+'-freeze.json') for k in ('public','private')}
    for tag in read(root/'public'/'manifest.json'):
        s,p,a,b,g=public(root,tag);r=discover(s,p,a,b,g)
        write(root/'predictions'/f'{tag}.json',r)
        print(tag,len(s.faces),r['components_detected'],sum(x['interface'] is not None for x in r['components']),flush=True)
    pins['predictions']=freeze(root,paths(root,'predictions'),'predictions-freeze.json')
    write(root/'pins.json',pins);write(root/'score.json',score(root,pins,replay=False))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);ap.add_argument('--seed',type=int,default=2103026);ap.add_argument('--count',type=int,default=2)
    ap.add_argument('--rescore',action='store_true');ap.add_argument('--expected-pins',type=Path)
    a=ap.parse_args()
    if a.rescore:
        need(a.expected_pins is not None,'external frozen pins required');pins=read(a.expected_pins)
        need(read(a.out/'pins.json')==pins,'pin inventory mismatch')
        r=score(a.out,pins);need(r==read(a.out/'score.json'),'score replay mismatch');print('exact frozen replay',r['cases'],r['totals'])
    else:
        need(1<=a.count<=3,'replica budget');run(a.out,a.seed,a.count)
if __name__=='__main__':main()
