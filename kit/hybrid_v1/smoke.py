"""Small original parts + local carve + preview smoke fixture."""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np
import parts
import carve

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    parts.reset()
    parts.grp('01 | tapered pedestal')
    parts.tube([(0,0,0),(0,0,.12),(0,0,.35),(0,0,.48)],[.56,.56,.32,.32],'35596d',N=32)
    parts.grp('02 | ellipsoid housing')
    parts.ellipsoid((0,0,.91),(.58,.37,.52),'c8a06b',N=40,M=24)
    parts.grp('03 | recessed face module')
    axes,xyz=carve.grid([(-.60,.60),(-.52,.52),(-.50,.50)],.012)
    stock=carve.ellipsoid(xyz,(0,0,0),(.51,.37,.40))
    cuts=[carve.ellipsoid(xyz,(x,-.30,.08),(.14,.18,.13)) for x in (-.20,.20)]
    p,f,stats=carve.carve(stock,cuts,axes)
    assert stats['removed_samples']>0 and stats['boundary_edges']==stats['nonmanifold_edges']==0
    parts.add(p+np.array([0,-.24,.95]),f,'e2c18e')
    parts.grp('04 | separate details')
    for x in (-.20,.20):parts.ellipsoid((x,-.49,1.03),(.065,.025,.065),'244557',N=24,M=12)
    parts.tube([(0,0,1.35),(0,0,1.52),(.08,0,1.68)],[.04,.028,.014],'35596d',N=18)
    path=a.out/'hybrid-fixture.glb';report=parts.export(path)
    (a.out/'build.json').write_text(json.dumps(dict(assembly=report,carve=stats),indent=2)+'\n')
    subprocess.run([sys.executable,str(Path(__file__).with_name('preview.py')),str(path),'--out',str(a.out/'preview'),'--frames','16','--width','640','--height','480'],check=True)
    reread=json.loads((a.out/'preview/audit.json').read_text())
    assert reread['triangles']==report['triangles'] and reread['modules']==report['modules'] and reread['source_unchanged']
    print('CPU3D Hybrid smoke: PASS',flush=True)
if __name__=='__main__':main()
