import sys,tempfile,json,unittest
from pathlib import Path
from copy import deepcopy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns11 import load,sha,topology
import negative_space_ns12 as n
from negative_space_ns12_trial import fixture,oracle,glb,run,read,score
from negative_space_ns12_cli import main

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.src=self.root/'source.glb'
        raw,self.truth,self.faces,self.p=fixture('add',np.random.default_rng(51));self.src.write_bytes(raw);self.s=load(self.src)
        self.q=n.request(self.s,self.p);self.res=self.reply(self.q)
    def tearDown(self):self.tmp.cleanup()
    def reply(self,q):
        return dict(schema='ns12-range-response-v1',request_sha256=n.digest(q),rows=[dict(index=i,family=a['family'],range=oracle(self.truth,self.faces,np.array(a['point']),np.array(a['direction'])),uncertainty=2e-6) for i,a in enumerate(q['rows'])])
    def preview(self,res=None):
        r=self.res if res is None else res
        return n.preview(self.s,self.p,self.q,r,n.digest(self.q),n.digest(r))
    def invalid(self,**kw):
        p=deepcopy(self.p);p.update(kw)
        with self.assertRaises(ValueError):n.request(self.s,p)
    def variant(self,family):
        raw,v,f,p=fixture(family,np.random.default_rng(14));path=self.root/'variant.glb';path.write_bytes(raw);return load(path),v,f,p
    def test_add_preview(self):
        r,b=self.preview();self.assertEqual(r['status'],'unapproved_preview');self.assertFalse(r['authorized']);self.assertIsNotNone(b)
    def test_cut_and_mixed(self):
        for family in ('cut','mixed','slanted'):
            s,v,f,p=self.variant(family);q=n.request(s,p);res=dict(schema='ns12-range-response-v1',request_sha256=n.digest(q),rows=[dict(index=i,family=a['family'],range=oracle(v,f,np.array(a['point']),np.array(a['direction'])),uncertainty=2e-6) for i,a in enumerate(q['rows'])]);r,b=n.preview(s,p,q,res,n.digest(q),n.digest(res));self.assertEqual(r['status'],'unapproved_preview')
    def test_source_unchanged(self):
        self.preview();self.assertEqual(self.src.read_bytes(),self.s.raw)
    def test_candidate_exact_attributes(self):
        r,b=self.preview();q=self.root/'c.glb';q.write_bytes(b);a=load(q)
        np.testing.assert_array_equal(a.faces,self.s.faces);keep=np.setdiff1d(np.arange(len(a.positions)),r['changed_vertices']);np.testing.assert_array_equal(a.positions[keep],self.s.positions[keep])
        for k in self.s.parts[0].attrs:
            if k!='POSITION':np.testing.assert_array_equal(a.parts[0].attrs[k],self.s.parts[0].attrs[k])
        self.assertEqual(a.document['images'],self.s.document['images']);self.assertEqual(a.document['materials'],self.s.document['materials'])
        self.assertEqual(a.document['extras']['ns12_preview']['authorized'],False);self.assertTrue(r['stale_normal_or_tangent_attributes'])
    def test_fresh_candidate_accuracy(self):
        r,b=self.preview();q=self.root/'c.glb';q.write_bytes(b);a=load(q);np.testing.assert_allclose(a.positions,self.truth,rtol=0,atol=2e-7)
    def test_candidate_not_source(self):
        r,b=self.preview();q=self.root/'c.glb';q.write_bytes(b);a=load(q);p=deepcopy(self.p);p['source_sha256']=a.source_sha256
        with self.assertRaises(ValueError):n.request(a,p)
    def test_rollback_exact(self):
        r,b=self.preview();self.assertEqual(n.rollback(self.s,self.p,self.q,self.res,n.digest(self.q),n.digest(self.res),r,b),self.s.raw)
    def test_receipt_changed(self):
        r,b=self.preview();r['authorized']=True
        with self.assertRaises(ValueError):n.verify(self.s,self.p,self.q,self.res,n.digest(self.q),n.digest(self.res),r,b)
    def test_candidate_changed(self):
        r,b=self.preview();z=bytearray(b);z[-2]^=1
        with self.assertRaises(ValueError):n.verify(self.s,self.p,self.q,self.res,n.digest(self.q),n.digest(self.res),r,bytes(z))
    def test_candidate_missing(self):
        r,b=self.preview()
        with self.assertRaises(ValueError):n.verify(self.s,self.p,self.q,self.res,n.digest(self.q),n.digest(self.res),r,None)
    def test_unexpected_candidate_on_overlay(self):
        z=deepcopy(self.res);z['rows'][0]['range']=None;r,b=self.preview(z);self.assertIsNone(b)
        with self.assertRaises(ValueError):n.verify(self.s,self.p,self.q,z,n.digest(self.q),n.digest(z),r,b'fake')
    def test_response_frozen_digest(self):
        z=deepcopy(self.res);z['rows'][0]['range']=None
        with self.assertRaises(ValueError):n.preview(self.s,self.p,self.q,z,n.digest(self.q),n.digest(self.res))
    def test_request_frozen_digest(self):
        q=deepcopy(self.q);q['rows'][0]['prediction']+=.01
        with self.assertRaises(ValueError):n.preview(self.s,self.p,q,self.res,n.digest(self.q),n.digest(self.res))
    def test_recomputed_wrong_request(self):
        q=deepcopy(self.q);q['rows'][0]['prediction']+=.01;res=deepcopy(self.res);res['request_sha256']=n.digest(q)
        with self.assertRaises(ValueError):n.preview(self.s,self.p,q,res,n.digest(q),n.digest(res))
    def test_missing_range(self):
        z=deepcopy(self.res);z['rows'][0]['range']=None;r,b=self.preview(z);self.assertIsNone(b);self.assertEqual(r['unresolved'],[0])
    def test_bad_uncertainty(self):
        z=deepcopy(self.res);z['rows'][0]['uncertainty']=.01;r,b=self.preview(z);self.assertIsNone(b)
    def test_false_veto(self):
        z=deepcopy(self.res);z['rows'][0]['range']=self.q['rows'][0]['baseline'];r,b=self.preview(z);self.assertIsNone(b)
    def test_wrong_family(self):
        z=deepcopy(self.res);z['rows'][0]['family']='impostor'
        with self.assertRaises(ValueError):self.preview(z)
    def test_wrong_index(self):
        z=deepcopy(self.res);z['rows'][0]['index']=1
        with self.assertRaises(ValueError):self.preview(z)
    def test_missing_row(self):
        z=deepcopy(self.res);z['rows'].pop()
        with self.assertRaises(ValueError):self.preview(z)
    def test_wrong_request_binding(self):
        z=deepcopy(self.res);z['request_sha256']='0'*64
        with self.assertRaises(ValueError):self.preview(z)
    def test_protected_neighbor(self):
        self.invalid(protected_faces=[int(np.flatnonzero(np.isin(self.s.faces,self.p['vertices']).any(1))[0])])
    def test_boundary(self):self.invalid(vertices=[6])
    def test_outside_vertex(self):self.invalid(vertices=[49])
    def test_radius(self):self.invalid(brush_radius=0)
    def test_brush_falloff(self):self.invalid(brush_center=[10,10])
    def test_displacement_budget(self):self.invalid(max_displacement=.0001)
    def test_zero_delta(self):self.invalid(delta=[0.])
    def test_nonfinite_delta(self):self.invalid(delta=[float('nan')])
    def test_duplicate_ids(self):self.invalid(vertices=[12,12],delta=[.05,.05])
    def test_same_family(self):self.invalid(families=['same','same'])
    def test_parallel(self):self.invalid(directions=[self.p['directions'][0]]*2)
    def test_opposite(self):self.invalid(directions=[self.p['directions'][0],(-np.array(self.p['directions'][0])).tolist()])
    def test_bad_frame(self):self.invalid(basis=np.zeros((3,3)).tolist())
    def test_source_binding(self):self.invalid(source_sha256='0'*64)
    def test_empty_patch(self):self.invalid(patch_faces=[])
    def test_duplicate_patch_id(self):self.invalid(patch_faces=self.p['patch_faces']+[self.p['patch_faces'][0]])
    def test_nonconvex(self):
        self.invalid(patch_faces=self.p['patch_faces'][2:])
    def test_nearby_obstacle(self):
        s,v,f,p=self.variant('obstacle')
        with self.assertRaisesRegex(ValueError,'swept prism'):n.request(s,p)
    def test_source_open(self):
        a=self.root/'open.glb';a.write_bytes(glb(self.s.positions,self.s.faces[:-1]));s=load(a);p=deepcopy(self.p);p['source_sha256']=s.source_sha256
        with self.assertRaisesRegex(ValueError,'closed'):n.request(s,p)
    def test_wrong_proposal_control(self):
        s,v,f,p=self.variant('wrong_proposal');q=n.request(s,p);res=dict(schema='ns12-range-response-v1',request_sha256=n.digest(q),rows=[dict(index=i,family=a['family'],range=oracle(v,f,np.array(a['point']),np.array(a['direction'])),uncertainty=2e-6) for i,a in enumerate(q['rows'])])
        r,b=n.preview(s,p,q,res,n.digest(q),n.digest(res));self.assertIsNone(b)
        for a,z in zip(q['rows'],res['rows']):z['range']=a['prediction']
        r,b=n.preview(s,p,q,res,n.digest(q),n.digest(res));self.assertIsNotNone(b);self.assertFalse(r['authorized'])
    def test_preview_cli(self):
        for name,obj in [('proposal',self.p),('request',self.q),('response',self.res)]:(self.root/name).write_bytes(n.canonical(obj))
        args=['--mesh',str(self.src),'--proposal',str(self.root/'proposal'),'--request',str(self.root/'request'),'--response',str(self.root/'response'),'--expected-request',n.digest(self.q),'--expected-response',n.digest(self.res),'--preview-dir',str(self.root/'preview')]
        main(['preview',*args]);main(['verify',*args]);main(['rollback',*args,'--out',str(self.root/'rb.glb')]);self.assertEqual((self.root/'rb.glb').read_bytes(),self.src.read_bytes())
        with self.assertRaises(FileExistsError):main(['preview',*args])
        with self.assertRaises(FileExistsError):main(['rollback',*args,'--out',str(self.src)])
    def test_freeze_and_rescore(self):
        out=self.root/'trial';r=run(out,23,1);assert r==score(out,r['hashes'])
        t=next((out/'truth').glob('*.npz'));t.write_bytes(t.read_bytes()+b'changed')
        with self.assertRaises(AssertionError):score(out,r['hashes'])

if __name__=='__main__':unittest.main()
