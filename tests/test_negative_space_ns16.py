import copy,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns8 import digest,Packet,View
from negative_space_ns8_cli import write_packet,write_json
from negative_space_ns9 import sealed
from negative_space_ns10 import mesh_hash,grid_dict,scan
from negative_space_ns10_cli import write_mesh
from negative_space_ns16 import bounds,proposal,plan,preview,verify,topology_guard,cavities,_distinct
from negative_space_ns16_trial import fixture,response,TRUST
from negative_space_ns16_cli import main,sha,read,read_candidate

def case(f='nub_missing',mode='honest'):
    m,s,p,b,t=fixture(f,1716);b=proposal(m,s,p,b);q=plan(m,s,p,b);rs,trust=response(q,t,p.grid,b,mode)
    return m,s,p,b,q,rs,trust,digest(trust),t
def run(f='nub_missing',mode='honest'):
    *args,t=case(f,mode);r,c=preview(*args);return r,c,args,t
class NS16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r,cls.c,cls.args,cls.truth=run()
    def test_01_add(self):
        self.assertEqual(len(self.r['staged']),1);self.assertEqual(self.r['status'],'unapproved_lattice_preview');self.assertFalse(self.r['authorized'])
    def test_02_cut(self):
        r,c,args,t=run('nub_extra');self.assertTrue(np.array_equal(scan(c,args[1]).grid,t))
    def test_03_broad_brush(self):
        self.assertGreater(len(self.args[3]['raw']),len(self.r['staged']))
    def test_04_nonparallel(self):
        self.assertFalse(_distinct({('a',0),('b',0)}));self.assertFalse(_distinct({('a',0),('a',1)}));self.assertTrue(_distinct({('a',0),('b',1)}))
    def test_05_bridge(self):
        r,c,args,t=run('bridge_extra');self.assertEqual(r['proposed_signature']['euler']-r['before']['euler'],2);self.assertTrue(np.array_equal(scan(c,args[1]).grid,t))
    def test_06_bridge_restore(self):
        r,c,args,t=run('bridge_missing');self.assertEqual(r['proposed_signature']['euler']-r['before']['euler'],-2);self.assertTrue(np.array_equal(scan(c,args[1]).grid,t))
    def test_07_explicit_topology(self):
        self.assertIn('topology_intent_mismatch',run('bridge_preserve')[0]['guards'])
    def test_08_hidden_void(self):
        r,c,*_=run('hidden_cavity');self.assertIsNone(c);self.assertEqual(len(r['evidence']['unknown']),1)
    def test_09_hidden_fill(self):
        r,c,*_=run('hidden_fill');self.assertIsNone(c);self.assertEqual(len(r['evidence']['unknown']),1)
    def test_10_window_one_axis(self):
        r,c,*_=run('window_plug');self.assertIsNone(c);w=r['evidence']['witnesses'][0];self.assertEqual({a for _,a in w['empty']},{2})
    def test_11_gap(self):
        r,c,*_=run('thin_gap');self.assertIsNone(c);self.assertEqual(len(r['evidence']['veto']),1)
    def test_12_split(self):
        self.assertIn('component_count_change',run('component_split')[0]['guards'])
    def test_13_merge(self):
        self.assertIn('component_count_change',run('component_merge')[0]['guards'])
    def test_14_protected_neighbor(self):
        self.assertIn('changed_face_touches_protected_or_outside_scope',run('protected_neighbor')[0]['guards'])
    def test_15_tight_roi(self):
        self.assertIn('changed_face_touches_protected_or_outside_scope',run('tight_roi')[0]['guards'])
    def test_16_non_lattice(self):
        self.assertIn('non_lattice_overlay_only',run('non_lattice')[0]['guards'])
    def test_17_clean_ridge(self):
        self.assertIsNone(run('ridge_clean')[1])
    def test_18_alias(self):
        self.assertIsNone(run('nub_missing','alias')[1])
    def test_19_single_lie(self):
        r,c,*_=run('nub_intended_absent','one_false');self.assertIsNone(c);self.assertGreater(len(r['evidence']['conflict']),0)
    def test_20_shared_lie(self):
        r,c,*_=run('nub_intended_absent','shared_false');self.assertIsNotNone(c);self.assertFalse(r['authorized'])
    def test_21_missing(self):
        self.assertIsNone(run('nub_missing','missing')[1])
    def test_22_interval(self):
        self.assertIsNone(run('nub_missing','interval')[1])
    def test_23_bad_anchor(self):
        self.assertIsNone(run('nub_missing','bad_anchor')[1])
    def test_24_multi_add(self):
        r,c,args,t=run('multi_add');self.assertEqual(len(r['staged']),2);self.assertTrue(np.array_equal(scan(c,args[1]).grid,t))
    def test_25_multi_cut(self):
        r,c,args,t=run('multi_cut');self.assertEqual(len(r['staged']),2);self.assertTrue(np.array_equal(scan(c,args[1]).grid,t))
    def test_26_thick_bridge(self):
        r,c,args,t=run('thick_bridge');self.assertEqual(len(r['staged']),2);self.assertTrue(np.array_equal(scan(c,args[1]).grid,t))
    def test_27_identical_inputs(self):
        for x,y in [('nub_missing','nub_intended_absent'),('bridge_extra','bridge_intended')]:
            a=case(x);b=case(y);self.assertEqual(mesh_hash(a[0]),mesh_hash(b[0]));self.assertEqual(a[3],b[3]);self.assertEqual(a[4],b[4]);self.assertFalse(np.array_equal(a[-1],b[-1]))
    def test_28_scale_and_clamp(self):
        m,s,p,b,*_=self.args
        for v in [0,-1,float('nan'),s.pitch*2.01]:
            q=copy.deepcopy(b['brush']);q['radius_world']=v
            with self.assertRaises(ValueError):bounds(p,s,q)
    def test_29_cavity_policy(self):
        g=np.ones((4,4,4),bool);g[1,1,1]=False;self.assertEqual(cavities(g),1);g[0,1,1]=False;self.assertEqual(cavities(g),0)
        a=dict(solid_components=1,cavities=0,surface_components=1,euler=2);b=a|dict(cavities=1,euler=4,surface_components=2)
        self.assertEqual(topology_guard(a,b,'handle_loss'),'component_or_cavity_change')
    def test_30_tampered_plan(self):
        a=list(self.args);q=copy.deepcopy(a[4]);q['blocks'][0]['rays'].pop();q.pop('sha256');a[4]=sealed(q)
        with self.assertRaises(ValueError):preview(*a)
    def test_31_tampered_brush(self):
        a=list(self.args);b=copy.deepcopy(a[3]);b['eligible'].pop();b.pop('sha256');a[3]=sealed(b)
        with self.assertRaises(ValueError):preview(*a)
    def test_32_tampered_registry(self):
        a=list(self.args);a[6]=copy.deepcopy(a[6]);a[6]['C']['lineage']='unknown'
        with self.assertRaises(ValueError):preview(*a)
    def test_33_tampered_response(self):
        a=list(self.args);a[5]=copy.deepcopy(a[5]);a[5]['blocks'][0]['geometry'].pop()
        with self.assertRaises(ValueError):preview(*a)
    def test_34_tampered_receipt(self):
        r=copy.deepcopy(self.r);r['authorized']=True
        with self.assertRaises(ValueError):verify(*self.args,r,self.c)
    def test_35_tampered_candidate(self):
        from negative_space_ns10 import Mesh
        c=Mesh(self.c.positions.copy(),self.c.faces.copy(),self.c.rgb.copy(),self.c.material.copy());c.rgb[0,0]^=1
        with self.assertRaises(ValueError):verify(*self.args,self.r,c)
    def test_36_attributes(self):
        m=self.args[0];c=self.c;keep=self.r['retained_source_faces'];self.assertTrue(np.array_equal(c.positions[:len(m.positions)],m.positions));self.assertTrue(np.array_equal(c.rgb[:len(m.rgb)],m.rgb));self.assertTrue(np.array_equal(c.faces[:len(keep)],m.faces[keep]));self.assertTrue(np.array_equal(c.material[:len(keep)],m.material[keep]))
    def test_37_cli(self):
        m,s,p,b,q,rs,trust,pin=self.args
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);write_mesh(d/'source.npz',m);write_packet(d/'packet.npz',p);write_json(d/'spec.json',grid_dict(s));write_json(d/'brush.json',b['brush']);write_json(d/'response.json',rs);write_json(d/'registry.json',trust)
            common=['--mesh',str(d/'source.npz'),'--spec',str(d/'spec.json'),'--packet',str(d/'packet.npz'),'--expected-source',sha(d/'source.npz')]
            main(['plan',*common,'--brush',str(d/'brush.json'),'--out',str(d/'plan')]);self.assertEqual(read(d/'plan/request.json'),q)
            rest=common+['--plan-dir',str(d/'plan'),'--response',str(d/'response.json'),'--registry',str(d/'registry.json'),'--expected-registry',pin,'--expected-response',rs['sha256'],'--expected-request',q['sha256']]
            main(['preview',*rest,'--out',str(d/'preview')]);r=read(d/'preview/receipt.json');self.assertEqual(r,self.r)
            flags=rest+['--preview-dir',str(d/'preview'),'--expected-receipt',r['sha256']]
            main(['verify',*flags]);main(['rollback',*flags,'--out',str(d/'restored.npz')]);self.assertEqual((d/'source.npz').read_bytes(),(d/'restored.npz').read_bytes())
            with self.assertRaises(FileExistsError):main(['rollback',*flags,'--out',str(d/'restored.npz')])
    def test_38_conflicting_mask(self):
        m,s,p,b,*_=self.args
        a=p.views[0];z=View('conflict','A',a.axis,-a.near,'mask',np.where(a.labels==1,2,1).astype(np.uint8))
        q=Packet(p.grid,p.color,p.roi,p.protected,p.views+(z,));r=proposal(m,s,q,b['brush']);self.assertFalse(r['eligible']);self.assertGreater(len(r['mask_blocked']),0)
    def test_39_replay(self):
        self.assertEqual(verify(*self.args,self.r,self.c),self.r)
if __name__=='__main__':unittest.main()
