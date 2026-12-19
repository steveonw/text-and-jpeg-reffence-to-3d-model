import copy,json,tempfile,unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns21 import *
from negative_space_ns21_trial import plates,load_bytes,run,read,score
from negative_space_ns21_cli import main
from negative_space_ns20 import contract as next_contract
from negative_space_ns12 import canonical

class RimDiscovery(unittest.TestCase):
    seed=2103026
    def get(self,name,replica=0):
        raw,p,a,b,g,t=plates(name,self.seed,replica);s=load_bytes(raw)
        return s,p,a,b,g,t
    def result(self,name):
        s,p,a,b,g,t=self.get(name);return discover(s,p,a,b,g)
    def accepted(self,name,kind=None,count=1):
        r=self.result(name);c=[x for x in r['components'] if x['interface'] is not None]
        self.assertEqual(len(c),count);self.assertFalse(r['authorized']);self.assertIsNone(r['target_depth']);self.assertEqual(r['preview_count'],0)
        if kind:self.assertTrue(all(x['kind']==kind for x in c))
        return r
    def guard(self,name,reason=None):
        r=self.accepted(name,count=0)
        if reason:self.assertTrue(any(reason in (x['reason'] or '') for x in r['components']),r)
        return r
    def test_rectangle(self):self.accepted('rect_through','background_supported_candidate')
    def test_ellipse(self):self.accepted('oval_through','background_supported_candidate')
    def test_two_openings(self):self.accepted('two_openings','background_supported_candidate',2)
    def test_pocket(self):self.accepted('pocket','appearance_only')
    def test_paint(self):self.accepted('paint','appearance_only')
    def test_shadow(self):self.accepted('shadow','appearance_only')
    def test_low_contrast(self):self.guard('low_contrast')
    def test_hidden_cavity(self):self.assertEqual(self.guard('solid'),self.guard('hidden_cavity'))
    def test_identical_cues(self):self.assertEqual(self.result('pocket'),self.result('paint'));self.assertEqual(self.result('paint'),self.result('shadow'))
    def test_shared_false(self):self.assertEqual(self.result('rect_through'),self.accepted('shared_false_mask','background_supported_candidate'))
    def test_existing_gap(self):self.guard('existing_gap')
    def test_one_false(self):self.guard('one_false_mask','disagreement')
    def test_unknown_upper(self):self.guard('unknown_upper','unavailable')
    def test_unknown_lower(self):self.guard('unknown_lower','unavailable')
    def test_unknown_away(self):self.accepted('unknown_away','background_supported_candidate')
    def test_tiny(self):self.guard('tiny','pixel budget')
    def test_coarse(self):self.guard('coarse','pixel budget')
    def test_crop(self):self.guard('cropped','viewport edge')
    def test_edge_notch(self):self.guard('edge_notch','silhouette')
    def test_shift(self):self.guard('shifted_mask')
    def test_mismatch(self):self.guard('mismatched_rim')
    def test_prism(self):self.guard('obstructed_prism','swept prism')
    def test_protected(self):self.guard('protected_halo','protected')
    def test_noise(self):self.assertEqual(self.guard('noise')['status'],'component_budget_withheld')
    def test_source_and_exact_rims(self):
        s,p,a,b,g,t=self.get('rect_through');r=discover(s,p,a,b,g)
        z=r['components'][0]['interface'];self.assertEqual(z['upper_faces'],t['expected_pairs'][0]['upper_faces']);self.assertEqual(z['lower_faces'],t['expected_pairs'][0]['lower_faces'])
        self.assertEqual(sha(s.raw),p['source_sha256']);self.assertGreater(z['component_rim_iou'],.95)
        self.assertTrue(verify(s,p,a,b,g,r,r['sha256']))
    def test_ns20_geometry_handoff(self):
        s,p,a,b,g,t=self.get('oval_through');z=discover(s,p,a,b,g)['components'][0]['interface']
        # Separately supplied test-only floor hypothesis and directions.
        d=np.array([[.42,.12,1.],[-.43,.17,1.]]);d/=np.linalg.norm(d,axis=1)[:,None];d=d@np.array(p['basis']).T
        prop={k:p[k] for k in ('source_sha256','origin','basis','scale','protected_faces')}
        prop.update(upper_faces=z['upper_faces'],lower_faces=z['lower_faces'],normal_scope=z['proposed_normal_scope'],floor_z=-.09,directions=d.tolist(),families=['simulated1','simulated2'])
        c=next_contract(s,prop);self.assertEqual(c['up'].tolist(),z['upper_faces'])
    def test_bad_source(self):
        s,p,a,b,g,t=self.get('rect_through');p['source_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'source pin'):discover(s,p,a,b,g)
    def test_bad_frame(self):
        s,p,a,b,g,t=self.get('rect_through');p['basis'][0][0]*=-1
        with self.assertRaisesRegex(ValueError,'frame'):discover(s,p,a,b,g)
    def test_add_depth_denied(self):
        s,p,a,b,g,t=self.get('rect_through');p['floor_z']=0
        with self.assertRaisesRegex(ValueError,'schema'):discover(s,p,a,b,g)
    def test_mask_unknown_not_bg(self):
        s,p,a,b,g,t=self.get('rect_through');a[:]=UNKNOWN;b[:]=UNKNOWN;p['image_sha256']=image_digest(a,b,g)
        r=discover(s,p,a,b,g);self.assertEqual(r['components_detected'],0);self.assertEqual(r['unknown_pixels'],a.size)
    def test_changed_image(self):
        s,p,a,b,g,t=self.get('rect_through');a[0,0]^=1
        with self.assertRaisesRegex(ValueError,'image pin'):discover(s,p,a,b,g)
    def test_invalid_mask(self):
        s,p,a,b,g,t=self.get('rect_through');a[0,0]=3;p['image_sha256']=image_digest(a,b,g)
        with self.assertRaisesRegex(ValueError,'mask state'):discover(s,p,a,b,g)
    def test_bad_shape(self):
        s,p,a,b,g,t=self.get('rect_through');p['shape']=[512,512]
        with self.assertRaisesRegex(ValueError,'budget'):discover(s,p,a,b,g)
    def test_bad_view(self):
        s,p,a,b,g,t=self.get('rect_through');p['viewport']=[1,1,0,0]
        with self.assertRaisesRegex(ValueError,'viewport'):discover(s,p,a,b,g)
    def test_verify_wrong_pin(self):
        s,p,a,b,g,t=self.get('rect_through');r=discover(s,p,a,b,g)
        with self.assertRaisesRegex(ValueError,'external'):verify(s,p,a,b,g,r,'x')
    def test_verify_mutation(self):
        s,p,a,b,g,t=self.get('rect_through');r=discover(s,p,a,b,g);r['authorized']=True
        with self.assertRaisesRegex(ValueError,'replay'):verify(s,p,a,b,g,r,r['sha256'])
    def test_cli(self):
        s,p,a,b,g,t=self.get('rect_through')
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);(d/'m.glb').write_bytes(s.raw);(d/'p.json').write_bytes(canonical(p));np.savez(d/'a.npz',upper=a,lower_native=b,gray=g)
            args=['--mesh',str(d/'m.glb'),'--packet',str(d/'p.json'),'--plates',str(d/'a.npz'),'--receipt',str(d/'r.json'),'--expected-source',s.source_sha256,'--expected-packet',digest(p)]
            main(['inspect']+args);r=read(d/'r.json');main(['verify']+args+['--expected-receipt',r['sha256']])
            with self.assertRaises(FileExistsError):main(['inspect']+args)
            self.assertEqual((d/'m.glb').read_bytes(),s.raw)
    def test_native_mirror(self):
        s,p,a,b,g,t=self.get('two_openings');r=discover(s,p,a,b,g)
        self.assertEqual(r['independent_directions'],1);self.assertEqual(r['opposite_conflict_pixels'],0)
        p['image_sha256']=image_digest(a,b[:,::-1],g);r=discover(s,p,a,b[:,::-1],g)
        self.assertGreater(r['opposite_conflict_pixels'],0);self.assertFalse(any(x['interface'] for x in r['components']))

if __name__=='__main__':unittest.main()
