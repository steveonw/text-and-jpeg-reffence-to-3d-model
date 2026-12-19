import json,sys,tempfile,unittest,struct
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
import negative_space_ns11 as n
from negative_space_ns11_trial import fixture,glb,camera,score,V,F
from negative_space_ns11_cli import main
class SceneTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.p=self.root/'src.glb';self.d,self.b=fixture()
    def tearDown(self):self.tmp.cleanup()
    def load(self,**kw):
        self.p.write_bytes(glb(self.d,self.b));return n.load(self.p,**kw)
    def bad(self):self.assertRaises(ValueError,self.load)
    def test_bytes_copy(self):
        s=self.load();q=self.root/'copy.glb';n.exact_copy(s,q);self.assertEqual(q.read_bytes(),self.p.read_bytes());self.assertEqual(n.sha(q.read_bytes()),s.source_sha256)
    def test_never_overwrite(self):
        s=self.load();self.assertRaises(FileExistsError,n.exact_copy,s,self.p)
    def test_raw_attributes(self):
        s=self.load();a=s.parts[0].attrs;np.testing.assert_array_equal(a['POSITION'],V);np.testing.assert_array_equal(a['TEXCOORD_0'],V[:,:2]*65535);self.assertEqual(a['COLOR_0'].dtype,np.uint8);np.testing.assert_array_equal(a['_CUSTOM'].ravel(),np.arange(8))
    def test_immutable_arrays(self):
        s=self.load()
        for a in [s.positions,s.faces,s.parts[0].matrix,*s.parts[0].attrs.values()]:self.assertFalse(a.flags.writeable)
    def test_embedded_texture(self):
        s=self.load();self.assertEqual(s.document['textures'][0]['source'],0);self.assertEqual(n.inventory(s)['images'],1);self.assertIn(b'PNG',s.binary)
    def test_index_order(self):
        s=self.load();np.testing.assert_array_equal(s.faces,F)
    def test_topology(self):
        s=self.load();t=n.inventory(s)['topology'];self.assertEqual((t['components'],t['boundary'],t['nonmanifold'],t['winding'],t['euler']),(1,0,0,0,2))
    def test_unindexed(self):
        self.d,self.b=fixture(unindexed=True);s=self.load();np.testing.assert_array_equal(s.faces,np.arange(36).reshape(-1,3));self.assertEqual(n.inventory(s)['topology']['boundary'],36)
    def test_two_primitives(self):
        self.d,self.b=fixture(two_primitives=True);s=self.load();self.assertEqual(n.face_record(s,13)['primitive'],1);self.assertEqual(n.face_record(s,13)['local_face'],1)
    def test_instances(self):
        self.d['nodes']=[{'children':[1,2]},{'mesh':0,'translation':[1,2,3]},{'mesh':0,'translation':[2,3,4]}];s=self.load();np.testing.assert_array_equal(s.positions[:8],V+[1,2,3]);np.testing.assert_array_equal(s.positions[8:],V+[2,3,4]);self.assertEqual(n.face_record(s,12)['node'],2)
    def test_matrix_column_major(self):
        m=np.eye(4);m[:3,3]=[2,3,4];self.d['nodes'][0]['matrix']=m.ravel(order='F').tolist();s=self.load();np.testing.assert_array_equal(s.positions,V+[2,3,4])
    def test_mirror_and_trs(self):
        self.d['nodes'][0].update(scale=[-2,3,1],translation=[4,0,0]);s=self.load();np.testing.assert_array_equal(s.positions,V*[-2,3,1]+[4,0,0]);self.assertTrue(n.face_record(s,0)['mirrored'])
    def test_parent_rotation(self):
        self.d['nodes']=[{'rotation':[0,0,np.sqrt(.5),np.sqrt(.5)],'children':[1]},{'mesh':0,'translation':[2,0,0]}];s=self.load();np.testing.assert_allclose(s.positions,np.c_[-V[:,1],V[:,0]+2,V[:,2]],atol=1e-12)
    def test_explicit_scene(self):
        self.d['scenes'].append({'nodes':[1]});self.d['nodes'].append({'mesh':0,'translation':[3,0,0]});s=self.load(scene_index=1);np.testing.assert_array_equal(s.positions,V+[3,0,0])
    def test_scene_ambiguous(self):
        del self.d['scene'];self.d['scenes'].append({'nodes':[0]});self.bad()
    def test_cycle(self):
        self.d['nodes'][0]['children']=[0];self.bad()
    def test_multiple_parent(self):
        self.d['nodes']=[{'children':[1,2]},{'mesh':0,'children':[2]},{'mesh':0}];self.bad()
    def test_trs_matrix_conflict(self):
        self.d['nodes'][0].update(matrix=np.eye(4).ravel().tolist(),scale=[1,1,1]);self.bad()
    def test_singular(self):
        self.d['nodes'][0]['scale']=[0,1,1];self.bad()
    def test_bad_quaternion(self):
        self.d['nodes'][0]['rotation']=[1,1,1,1];self.bad()
    def test_skin_rejected(self):
        self.d['nodes'][0]['skin']=0;self.bad()
    def test_morph_rejected(self):
        self.d['meshes'][0]['primitives'][0]['targets']=[{'POSITION':0}];self.bad()
    def test_animation_rejected(self):
        self.d['animations']=[{}];self.bad()
    def test_extension_rejected(self):
        self.d['extensionsUsed']=['KHR_draco_mesh_compression'];self.bad()
    def test_alpha_rejected(self):
        self.d['materials'][0]['alphaMode']='MASK';self.bad()
    def test_external_image_rejected(self):
        self.d['images'][0]={'uri':'not-read.png'};self.bad()
    def test_external_bin_rejected(self):
        self.d['buffers'][0]['uri']='not-read.bin';self.bad()
    def test_invalid_buffer_range(self):
        self.d['bufferViews'][0]['byteLength']=1;self.bad()
    def test_sparse_rejected(self):
        self.d['accessors'][0]['sparse']={};self.bad()
    def test_stride_rejected(self):
        self.d['bufferViews'][0]['byteStride']=10;self.bad()
    def test_mismatched_attribute_count(self):
        self.d['accessors'][3]['count']=4;self.bad()
    def test_invalid_index(self):
        self.b=self.b[:288]+struct.pack('<H',999)+self.b[290:];self.bad()
    def test_mode_rejected(self):
        self.d['meshes'][0]['primitives'][0]['mode']=5;self.bad()
    def test_unsupported_semantic(self):
        self.d['meshes'][0]['primitives'][0]['attributes']['MYSTERY']=0;self.bad()
    def test_raster_depth(self):
        s=self.load();r=n.raster(s,camera());self.assertEqual((r['face']>=0).sum(),64);np.testing.assert_array_equal(r['depth'][:8,:8],np.ones((8,8)));self.assertFalse(r['authorized'])
    def test_trace_identity(self):
        s=self.load();cam=camera();q=n.trace(s,cam,1,2);r=n.raster(s,cam);self.assertEqual(q['first_hit']['global_face'],r['face'][2,1]);np.testing.assert_allclose(q['first_hit']['world'],[1.5/8,2.5/8,1]);np.testing.assert_allclose(q['first_hit']['interpolated_attributes']['TEXCOORD_0'],[1.5/8,2.5/8]);self.assertEqual(len(q['hits']),2)
    def test_trace_empty(self):
        s=self.load();q=n.trace(s,camera(),20,20);self.assertEqual(q['hits'],[]);self.assertIsNone(q['first_hit']);self.assertFalse(q['authorized'])
    def test_trace_tie(self):
        s=self.load();q=n.trace(s,camera(),2,2);r=n.raster(s,camera());self.assertTrue(q['tie']);self.assertTrue(r['ties'][2,2]);self.assertIsNone(q['first_hit'])
    def test_opposite_camera(self):
        s=self.load();q=n.trace(s,camera(2,-1),1,2);self.assertAlmostEqual(q['first_hit']['world'][2],0)
    def test_cam_bad_basis(self):
        s=self.load();c=camera();c['down']=c['right'];self.assertRaises(ValueError,n.raster,s,c)
    def test_trace_bounds(self):
        s=self.load();self.assertRaises(ValueError,n.trace,s,camera(),64,1)
    def test_same_depth_primitives_ambiguous(self):
        self.d,self.b=fixture(two_primitives=True);s=self.load();q=n.trace(s,camera(),1,2);self.assertIsNone(q['first_hit']);self.assertTrue(q['tie'])
    def test_occlusion(self):
        self.d['nodes']=[{'children':[1,2]},{'mesh':0},{'mesh':0,'translation':[0,0,3]}];s=self.load();q=n.trace(s,camera(),1,2);self.assertEqual(q['first_hit']['node'],2);self.assertEqual(len(q['hits']),4)
    def test_candidate_mask_not_evidence(self):
        model=np.ones((5,5),bool);ref=np.zeros_like(model);q=n.compare_masks(model,ref,~ref);self.assertEqual(q['metrics']['deep_exact_extra'],25);self.assertFalse(q['metrics']['authorized'])
    def test_unavailable_not_empty(self):
        r=np.ones((5,5),bool);f=np.zeros_like(r);a=np.ones_like(r);a[2,2]=False;q=n.compare_masks(r,f,~f,available=a);self.assertTrue(q['unknown'][2,2]);self.assertFalse(q['deep_extra'][2,1])
    def test_no_exact_extra(self):
        r=np.ones((5,5),bool);f=np.zeros_like(r);q=n.compare_masks(r,f,f);self.assertEqual(q['metrics']['deep_exact_extra'],0)
    def test_empty_iou(self):
        r=np.zeros((5,5),bool);self.assertIsNone(n.compare_masks(r,r,~r)['metrics']['iou'])
    def test_cli_inventory_copy_raster_trace(self):
        s=self.load();c=self.root/'camera.json';c.write_text(json.dumps(camera()));base=['--mesh',str(self.p)]
        for cmd,extra in [('inventory',[]),('copy',[]),('raster',['--camera',str(c)]),('trace',['--camera',str(c),'--pixel','1','2'])]:
            main([cmd,*base,*extra,'--out',str(self.root/cmd)])
        self.assertEqual((self.root/'copy').read_bytes(),self.p.read_bytes());self.assertFalse(json.loads((self.root/'trace').read_text())['authorized'])
    def test_analytic_trial(self):
        t=score(11,4);self.assertEqual(t['totals']['bad_mask']+t['totals']['bad_depth']+t['totals']['bad_source_trace'],0)
if __name__=='__main__':unittest.main()
