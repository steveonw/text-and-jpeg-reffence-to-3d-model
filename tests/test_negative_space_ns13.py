import sys,tempfile,unittest,json
from copy import deepcopy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
import negative_space_ns13 as n
from negative_space_ns13_trial import fixture,glb
from negative_space_ns11 import load,sha
from negative_space_ns12_trial import oracle

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.dir=Path(cls.tmp.name)
        raw,cls.truth,cls.faces,cls.p=fixture('add');cls.path=cls.dir/'src.glb';cls.path.write_bytes(raw)
        cls.s=load(cls.path);cls.i=n.SceneIndex(cls.s);cls.q=n.request(cls.i,cls.p)
        cls.r=dict(schema='ns13-response-v1',request_sha256=n.digest(cls.q),rows=[dict(index=j,family=a['family'],range=oracle(cls.truth,cls.faces,np.array(a['point']),np.array(a['direction']))/cls.p['scale'],uncertainty=n.EPS) for j,a in enumerate(cls.q['rows'])])
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def preview(self,r=None):
        r=deepcopy(self.r if r is None else r);return n.preview(self.i,self.p,self.q,r,n.digest(self.q),n.digest(r))
    def invalid(self,**kw):
        p=deepcopy(self.p);p.update(kw)
        with self.assertRaises(ValueError):n.request(self.i,p)
    def test_dense_source(self):
        self.assertGreater(len(self.s.faces),20000);self.assertEqual(self.i.audit['boundary'],0)
    def test_brush_preview(self):
        rec,b=self.preview();self.assertEqual(rec['status'],'unapproved_preview');self.assertFalse(rec['authorized']);self.assertEqual(len(rec['normal_vertices']),9);self.assertEqual(len(rec['normal_support_faces']),32)
    def test_scope_bin_and_truth(self):
        r,b=self.preview();path=self.dir/'candidate.glb';path.write_bytes(b);a=load(path)
        np.testing.assert_array_equal(a.faces,self.s.faces);np.testing.assert_allclose(a.positions,self.truth,atol=2e-7,rtol=0)
        np.testing.assert_allclose(a.parts[0].attrs['NORMAL'],n.normals(a.positions,a.faces),atol=1e-6,rtol=0)
        for k in ('COLOR_0','TEXCOORD_0'):np.testing.assert_array_equal(a.parts[0].attrs[k],self.s.parts[0].attrs[k])
        self.assertEqual(a.document['materials'],self.s.document['materials']);self.assertEqual(a.document['images'],self.s.document['images'])
        diff=np.flatnonzero(np.frombuffer(a.binary,'u1')!=np.frombuffer(self.s.binary,'u1'))
        allowed=np.r_[np.ravel(self.i.pos[0]+12*np.array(r['changed_vertices'])[:,None]+np.arange(12)),np.ravel(self.i.norm[0]+12*np.array(r['normal_vertices'])[:,None]+np.arange(12))]
        self.assertTrue(np.isin(diff,allowed).all());self.assertEqual(self.path.read_bytes(),self.s.raw)
    def test_candidate_not_source(self):
        r,b=self.preview();path=self.dir/'prev.glb';path.write_bytes(b)
        with self.assertRaisesRegex(ValueError,'candidate'):n.SceneIndex(load(path))
    def test_rollback(self):
        r,b=self.preview();self.assertEqual(n.rollback(self.i,self.p,self.q,self.r,n.digest(self.q),n.digest(self.r),r,b),self.s.raw)
    def test_tampered_receipt(self):
        r,b=self.preview();r['authorized']=True
        with self.assertRaises(ValueError):n.rollback(self.i,self.p,self.q,self.r,n.digest(self.q),n.digest(self.r),r,b)
    def test_tampered_bytes(self):
        r,b=self.preview()
        with self.assertRaises(ValueError):n.rollback(self.i,self.p,self.q,self.r,n.digest(self.q),n.digest(self.r),r,b+b'x')
    def test_missing(self):
        r=deepcopy(self.r);r['rows'][0]['range']=None;a,b=self.preview(r);self.assertEqual(a['status'],'overlay_only');self.assertIsNone(b)
    def test_excess_uncertainty(self):
        r=deepcopy(self.r);r['rows'][0]['uncertainty']=3*n.EPS;self.assertEqual(self.preview(r)[0]['status'],'overlay_only')
    def test_mask_not_range(self):
        r=deepcopy(self.r);r['rows'][0]['range']='foreground';self.assertEqual(self.preview(r)[0]['status'],'overlay_only')
    def test_hash(self):
        with self.assertRaisesRegex(ValueError,'digest'):n.preview(self.i,self.p,self.q,self.r,'0'*64,n.digest(self.r))
    def test_scale(self):
        for val in (0,-1,float('inf'),1e-10):self.invalid(scale=val)
    def test_protected_halo(self):
        m=n.model(self.i,self.p);protected=np.setdiff1d(m[6],m[4])[0];self.invalid(protected_faces=[int(protected)])
    def test_wrong_source(self):self.invalid(source_sha256='0'*64)
    def test_face_ids(self):self.invalid(patch_faces=self.p['patch_faces']+[self.p['patch_faces'][0]])
    def test_fixed_boundary(self):self.invalid(vertices=[int(n.model(self.i,self.p)[7][0])])
    def test_far_brush(self):self.invalid(brush_center=[20,20])
    def test_same_family(self):self.invalid(families=['same','same'])
    def test_parallel(self):self.invalid(directions=[self.p['directions'][0]]*2)
    def test_narrow_halo(self):
        f=self.i.incident(self.p['vertices']);self.invalid(patch_faces=f.tolist())
    def test_ray_broad_phase_equivalence(self):
        m=n.model(self.i,self.p);q=m[2];f=self.s.faces;d=np.array([.35,.18,1.]);d/=np.linalg.norm(d)
        ray=n.RayIndex(q,f,d);rng=np.random.default_rng(112)
        for point in np.r_[q[self.p['vertices']],rng.uniform(-12,12,(30,3))]:
            a,b=ray.hit(point),n.first_hit(q,f,point,d)
            if a is None or b is None:self.assertIs(a,b)
            else:self.assertEqual(a,b)
    def test_grazing_kept(self):
        v=np.array([[0,0,0],[0,0,1],[0,1,0],[0,0,-1],[1,0,-1],[0,1,-1]],float);f=np.array([[0,1,2],[3,4,5]])
        d=np.array([0,0,1.]);p=np.array([0,0,0.]);self.assertIsNone(n.RayIndex(v,f,d).hit(p))
    def test_disconnected_obstacle_and_occluder(self):
        for family,reason in [('obstacle','swept prism'),('occluder','not visible'),('custom_normal','authored')]:
            raw,_,_,p=fixture(family);path=self.dir/(family+'.glb');path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,reason):n.request(n.SceneIndex(load(path)),p)
    def test_attribute_semantic_alias(self):
        from dataclasses import replace
        part=self.s.parts[0];attrs=dict(part.accessor_ids);attrs['COLOR_0']=attrs['NORMAL']
        s=replace(self.s,parts=(replace(part,accessor_ids=attrs),))
        with self.assertRaisesRegex(ValueError,'aliased NORMAL semantic'):n.SceneIndex(s)
    def test_near_coincident_seam(self):
        v=self.s.positions.copy();f=self.s.faces.copy();i=self.p['vertices'][0]
        x=v[i];tet=np.array([x,x+[.001,0,.002],x+[0,.001,.002],x+[0,0,.004]])
        tf=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        raw=glb(np.r_[v,tet],np.r_[f,tf+len(v)]);path=self.dir/'seam.glb';path.write_bytes(raw);p=deepcopy(self.p);p['source_sha256']=sha(raw)
        with self.assertRaisesRegex(ValueError,'seam'):n.request(n.SceneIndex(load(path)),p)
if __name__=='__main__':unittest.main()
