import copy,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns24 import *
from negative_space_ns24_trial import fixture,inputs,analytic,local,acquisition,independent_audit
from negative_space_ns22_trial import Oracle
from negative_space_ns21_trial import load_bytes

class CompositionTests(unittest.TestCase):
    @classmethod
    def build(cls,family,modes,fault='honest'):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'public').mkdir()
            t=fixture(root,2404026,0,family,modes,fault)
            s,p,a,b,g,reg,protect=inputs(root,t['id']);o=Oracle(analytic(s,p,t['pairs'])[0])
            def ac(pp,q,stage,c):return acquisition(o,pp,q,stage,fault,c['interface']['upper_faces']==t['pairs'][-1]['upper_faces'])
            L=local(s,p,a,b,g,reg,ac);d=L['discovery'];js=L['journals'];pins=[digest(j) for j in js]
            return (s,p,a,b,g,d,d['sha256'],js,pins,protect),t,o
    @classmethod
    def setUpClass(cls):
        cls.args,cls.t,cls.o=cls.build('mixed',['through','pocket'])
        cls.q=request(*cls.args);cls.rs=acquisition(cls.o,cls.args[1],cls.q,'joint')
        cls.r,cls.raw=preview(*cls.args,cls.q,cls.rs,digest(cls.q),digest(cls.rs))
    def test_joint_subsets(self):
        self.assertEqual(set(self.q['subsets']),{'0','1','2','3'});self.assertEqual(self.q['full_subset'],'3')
        for c in self.q['coverage']:
            self.assertTrue(all(x>=2 for x in c['full_vs_proper_subset'].values()))
        self.assertEqual(len(set(r['family'] for r in self.q['rows'])),2)
    def test_success(self):
        self.assertEqual(self.r['status'],'unapproved_combined_preview');self.assertIsNotNone(self.raw);self.assertFalse(self.r['authorized'])
        self.assertEqual(set(x[0] for x in self.r['family_winners'].values()),{'3'})
        self.assertEqual(self.r['certificate']['euler_delta'],-2)
    def test_independent_audit(self):
        s,p,*_=self.args
        v=independent_audit(s,load_bytes(self.raw),p,self.t,self.r['certificate'])
        self.assertTrue(v['correct']);self.assertEqual(v['state_disagreements'],0);self.assertGreater(v['outside_normal_faces'],0)
    def test_rollback(self):
        s=self.args[0];self.assertEqual(verify(*self.args,self.q,self.rs,digest(self.q),digest(self.rs),self.r,self.r['sha256'],self.raw),s.raw)
    def test_duplicate(self):
        a=list(self.args);a[7]=[a[7][0]]*2;a[8]=[a[8][0]]*2
        with self.assertRaisesRegex(ValueError,'duplicate local journal'):request(*a)
    def test_order_independent(self):
        a=list(self.args);a[7]=a[7][::-1];a[8]=a[8][::-1]
        self.assertEqual(request(*a),self.q)
    def test_external_journal_pin(self):
        a=list(self.args);a[8]=['bad',a[8][1]]
        with self.assertRaisesRegex(ValueError,'journal pin'):request(*a)
    def test_changed_decision(self):
        a=list(self.args);a[7]=copy.deepcopy(a[7]);a[7][0]['decision']['authorized']=True;a[8]=[digest(j) for j in a[7]]
        with self.assertRaisesRegex(ValueError,'not verified preview'):request(*a)
    def test_rebound_plan(self):
        a=list(self.args);a[7]=copy.deepcopy(a[7]);a[7][0]['plan']['proposal']['floor_z']+=.01;a[8]=[digest(j) for j in a[7]]
        with self.assertRaisesRegex(ValueError,'local plan replay'):request(*a)
    def test_late_protection(self):
        a=list(self.args);s=a[0];u=a[7][0]['plan']['proposal'];verts=np.unique(s.faces[u['upper_faces']+u['lower_faces']]);halo=np.flatnonzero(np.isin(s.faces,verts).any(1))
        a[9]=[int(np.setdiff1d(halo,u['upper_faces']+u['lower_faces'])[0])]
        with self.assertRaisesRegex(ValueError,'protected halo'):request(*a)
    def test_shared_normal_halo(self):
        a,t,o=self.build('near_halo',['through','through'])
        self.assertEqual(len(a[7]),2);self.assertTrue(all(j['decision']['status']=='unapproved_preview' for j in a[7]))
        with self.assertRaisesRegex(ValueError,'shared full normal halo'):request(*a)
    def test_missing_local(self):
        a,t,o=self.build('missing_local',['through','pocket'],'local_missing')
        with self.assertRaisesRegex(ValueError,'local decision not verified preview'):request(*a)
    def test_request_pin(self):
        with self.assertRaisesRegex(ValueError,'external joint'):preview(*self.args,self.q,self.rs,'bad',digest(self.rs))
    def test_request_tamper_resealed(self):
        q=copy.deepcopy(self.q);q['rows'][0]['predictions']['3']['state']='unavailable'
        r=copy.deepcopy(self.rs);r['request_sha256']=digest(q)
        with self.assertRaisesRegex(ValueError,'request replay'):preview(*self.args,q,r,digest(q),digest(r))
    def test_joint_missing(self):
        r=copy.deepcopy(self.rs);r['rows'][0].update(state='unavailable',value=None,uncertainty=None)
        d,b=preview(*self.args,self.q,r,digest(self.q),digest(r));self.assertIsNone(b);self.assertEqual(d['status'],'overlay_only')
    def test_joint_wrong_row(self):
        r=copy.deepcopy(self.rs);r['rows'][0]['index']=True
        with self.assertRaisesRegex(ValueError,'row identity'):preview(*self.args,self.q,r,digest(self.q),digest(r))
    def test_joint_nonhit_range(self):
        r=copy.deepcopy(self.rs);r['rows'][0].update(state='clear',value=0,uncertainty=None)
        with self.assertRaisesRegex(ValueError,'nonhit'):preview(*self.args,self.q,r,digest(self.q),digest(r))
    def test_joint_subset_not_full(self):
        r=copy.deepcopy(self.rs)
        for x,y in zip(r['rows'],self.q['rows']):
            v=y['predictions']['1'];x.update(**v,uncertainty=EPS/8 if v['state']=='hit' else None)
        d,b=preview(*self.args,self.q,r,digest(self.q),digest(r));self.assertIsNone(b);self.assertEqual(d['family_winners'],{'joint-D':['1'],'joint-E':['1']})
    def test_joint_overuncertain(self):
        r=copy.deepcopy(self.rs);x=next(x for x in r['rows'] if x['state']=='hit');x['uncertainty']=2*TOL
        with self.assertRaisesRegex(ValueError,'range bounds'):preview(*self.args,self.q,r,digest(self.q),digest(r))
    def test_bad_candidate(self):
        with self.assertRaisesRegex(ValueError,'decision replay'):verify(*self.args,self.q,self.rs,digest(self.q),digest(self.rs),self.r,self.r['sha256'],self.raw+b'!')
    def test_aggregate_budget(self):
        from unittest.mock import patch
        with patch('negative_space_ns24.MAX_SUBSET_FACES',1):
            with self.assertRaisesRegex(ValueError,'aggregate subset geometry budget'):request(*self.args)
    def test_overlap_prism_guard(self):
        x=dict(faces=np.array([1]),verts=np.array([1]),halo=np.array([1]),lo=np.array([0.,0.]),hi=np.array([1.,1.]))
        y=dict(faces=np.array([2]),verts=np.array([2]),halo=np.array([2]),lo=np.array([.5,.5]),hi=np.array([1.5,1.5]))
        with self.assertRaisesRegex(ValueError,'prism boxes'):check_pair(x,y)
        y['lo']=np.array([1.000001,.5])
        with self.assertRaisesRegex(ValueError,'prism boxes'):check_pair(x,y)
        y['lo']=np.array([1.1,.5]);check_pair(x,y)
    def test_three_pockets_remap(self):
        a,t,o=self.build('three_pockets',['pocket','pocket','pocket']);q=request(*a);self.assertEqual(len(q['subsets']),8)
        r0=acquisition(o,a[1],q,'joint');r,b=preview(*a,q,r0,digest(q),digest(r0));self.assertIsNotNone(b)
        cand=load_bytes(b);v=independent_audit(a[0],cand,a[1],t,r['certificate']);self.assertTrue(v['correct']);self.assertEqual(v['euler_delta'],0)
        cs=r['certificate']['layout'];self.assertEqual(len(cs),3)
        self.assertEqual(cs[1]['new_vertex_start'],cs[0]['new_vertex_start']+cs[0]['new_vertex_count'])
        self.assertEqual(cs[2]['new_vertex_start'],cs[1]['new_vertex_start']+cs[1]['new_vertex_count'])
if __name__=='__main__':unittest.main()
