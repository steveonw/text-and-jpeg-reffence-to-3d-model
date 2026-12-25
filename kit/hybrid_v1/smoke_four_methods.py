"""Independent synthetic fixture exercising all four production methods."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
import parts, carve
from loft import Sweep, Profile, build_loft
from fastcut import layered_profiles, rectangle, row_shell
from preview import read_glb

def closed(p, f):
    assert len(p) and len(f) and np.isfinite(p).all()
    assert int(f.min()) >= 0 and int(f.max()) < len(p)
    e = np.concatenate((f[:, [0,1]], f[:, [1,2]], f[:, [2,0]])).astype("i8")
    a = np.sort(e, axis=1)
    k = a[:,0]*len(p)+a[:,1]
    _, inv, count = np.unique(k, return_inverse=True, return_counts=True)
    assert (count == 2).all()
    assert not np.bincount(inv, weights=np.where(e[:,0]<e[:,1],1,-1)).any()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    out=parser.parse_args().out;out.mkdir(parents=True,exist_ok=True)
    parts.reset()
    def add(name, p, f, color):
        closed(p,f); parts.grp(name);parts.add(p,f,color)
    parts.grp("PARTS | pedestal")
    parts.ellipsoid((0,0,.13),(.45,.33,.13),"425a67")
    p,f,_,_=Sweep([(0,0,.23),(0,0,.52),(0,-.08,.76)],[(.20,.18),(.24,.20),(.15,.12)]).skin(32,24)
    add("LOFT | curved body",p,f,"578269")
    stations=np.array([.75,.82,.94,1.02])
    p,f=build_loft(Profile(stations,np.zeros((4,2)),np.tile([.15,.14,.11,.14],(4,1))*np.array([[.7],[1.],[1.],[.5]])),24,32)
    add("LOFT | radial crown",p,f,"a7b69b")
    p,f=layered_profiles(rectangle(-.18,.18,.38,.70),[([rectangle(-.12,-.05,.45,.62)],None),([rectangle(.04,.12,.48,.57)],.015)],-.025,.04)
    add("FASTCUT | through-hole and groove",p+[0,-.21,0],f,"c29b55")
    def field(x,z):
        return -.035+0*x, .035-.014*np.exp(-100*x*x), None
    p,f=row_shell(np.linspace(.31,.49,16),np.linspace(.12,.08,16),field,18)
    add("FASTCUT | row relief",p+[.19,0,0],f,"ba7855")
    axes,xyz=carve.grid([(-.24,.24),(-.24,.24),(-.24,.24)],.01)
    p,f,stats=carve.carve(carve.ellipsoid(xyz,(0,0,0),(.16,.16,.16)),[carve.ellipsoid(xyz,(0,-.145,.02),(.07,.10,.07))],axes)
    assert stats["removed_samples"]>0
    add("CARVE | recessed upper housing",p+[0,-.10,1.12],f,"d9c39e")
    path=out/"four-method-fixture.glb"; report=parts.export(path)
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    p,n,c,f,modules=read_glb(path)
    assert np.isfinite(p).all() and np.isfinite(n).all() and f.max()<len(p)
    assert len(f)==report["triangles"] and len(modules)==report["modules"]
    subprocess.run([sys.executable,str(Path(__file__).with_name("preview.py")),str(path),"--out",str(out/"preview"),"--frames","0","--width","640","--height","480"],check=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==h
    audit=json.loads((out/"preview/audit.json").read_text())
    assert audit["source_unchanged"] and audit["triangles"]==report["triangles"]
    (out/"build.json").write_text(json.dumps(dict(assembly=report,carve=stats,sha256=h,source_unchanged=True),indent=2)+"\n")
    print("CPU3D four-method smoke: PASS")

if __name__=="__main__":
    main()
