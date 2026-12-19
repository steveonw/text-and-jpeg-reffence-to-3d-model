"""Re-evaluate two NS.14 alternate-frame Delaunay controls, separate from
fresh NS.15 study. Receipt generation uses NS.14 fixture only (no target use).
"""
import argparse
from pathlib import Path
from negative_space_ns11 import load,sha
from negative_space_ns12 import digest
from negative_space_ns12_trial import write,read,freeze,check
from negative_space_ns13 import SceneIndex
from negative_space_ns14_trial import surface,decision,FAMILIES
from negative_space_ns15 import analyze

def run(out):
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for family in ('delaunay_add','delaunay_cut'):
        seed=1403026+100+FAMILIES.index(family);raw,_,_,c=surface(family,seed)
        tag=family+'-01';path=out/(tag+'.glb');path.write_bytes(raw);idx=SceneIndex(load(path));r=decision(idx,c);assert r['status']=='request' and r['region']['frames'][-1]['frame']=='seed_face_normal'
        a=analyze(idx,r['region'],digest(r['region']));write(out/(tag+'.json'),dict(old=r,analysis=a,config=c))
        rows.append(dict(tag=tag,source_sha256=sha(raw),direction_turn_deg=a['diagnostics'].get('direction_turn_deg'),status=a['status'],reason=a['reason'],authorized=False))
    write(out/'results.json',dict(schema='ns15-carryover-v1',rows=rows));freeze(out,list(out.iterdir()));return rows
def replay(out):
    check(out);result=read(out/'results.json')
    for row in result['rows']:
        tag=row['tag'];idx=SceneIndex(load(out/(tag+'.glb')));x=read(out/(tag+'.json'));assert decision(idx,x['config'])==x['old'];assert analyze(idx,x['old']['region'],digest(x['old']['region']))==x['analysis'];assert idx.s.source_sha256==row['source_sha256']
    return result['rows']
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--replay',action='store_true');a=p.parse_args();print(replay(Path(a.out)) if a.replay else run(Path(a.out)))
if __name__=='__main__':main()
