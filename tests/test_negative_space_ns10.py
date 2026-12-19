import sys,tempfile,unittest,json
from pathlib import Path
from dataclasses import replace
from copy import deepcopy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kit"))
from negative_space_ns10 import *
from negative_space_ns10_cli import read_mesh,write_mesh,write_obj,verify_obj,main
from negative_space_ns10_trial import fixture,box_mesh,join,check_lattice_rays,views
from negative_space_ns8 import propose,verify,digest,Packet,View,FG,BG
from negative_space_ns8_operator import choose
from negative_space_ns8_cli import write_packet,write_json
from negative_space_ns9 import plan
from negative_space_ns9_trial import acquisition

class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.s,cls.p,cls.e,cls.t,_=fixture("nub",np.random.default_rng(56))
        _,_,cls.j=propose(cls.p,choose(cls.p));q=plan(cls.p,cls.j,96,"occlusion_two");rs,reg=acquisition(cls.p,cls.j,q,cls.t,"honest");cls.ri=(q,rs,reg,digest(reg))
        cls.r,cls.c,cls.sc=propose_mesh(cls.m,cls.s,cls.p,cls.j,cls.ri,cls.e)
    def op(self,group,scenario="honest",with_range=True,with_mask=True):
        m,s,p,e,t,_=fixture(group,np.random.default_rng(345));_,_,j=propose(p,choose(p));q=plan(p,j,96,"occlusion_two");rs,reg=acquisition(p,j,q,t,scenario)
        r,c,sc=propose_mesh(m,s,p,j,(q,rs,reg,digest(reg)) if with_range else None,e if with_mask else None);return m,s,p,e,t,j,r,c,sc
    def test_source_scan_exact(self):
        np.testing.assert_array_equal(self.sc.grid,self.p.grid);self.assertTrue(self.sc.known.all());self.assertEqual(check_lattice_rays(self.sc,self.p.grid),3*16*16)
    def test_opposite_face_mapping(self):
        pos=np.argwhere(self.p.grid)[0];u,v=map(int,pos[1:]);x=trace(self.sc,0,-1,u,v);y=trace(self.sc,0,1,u,v)
        self.assertEqual(x["events"],list(reversed(y["events"])));self.assertEqual(x["cells"],list(reversed(y["cells"])))
        self.assertEqual(x["first_hit"]["sign"],-1);self.assertEqual(y["first_hit"]["sign"],1)
    def test_triangle_hit_coordinates(self):
        a=0;pos=np.argwhere(self.p.grid)[0];u,v=map(int,pos[1:]);r=trace(self.sc,a,-1,u,v);hit=r["first_hit"]
        local=(self.m.positions-np.array(self.s.origin))/self.s.pitch
        for f in hit["faces"]:self.assertTrue(np.allclose(local[self.m.faces[f],a],hit["depth"]))
    def test_empty_ray(self):
        r=trace(self.sc,0,-1,0,0);self.assertIsNone(r["first_hit"]);self.assertTrue(all(c["state"]=="empty" for c in r["cells"]))
    def test_trace_bounds(self):
        with self.assertRaises(ValueError):trace(self.sc,0,-1,16,0)
    def test_binding_grid(self):
        p=replace(self.p,grid=np.zeros_like(self.p.grid));out,r=bind_packet(self.m,self.s,p);np.testing.assert_array_equal(out.grid,self.p.grid);self.assertFalse(r["authorized"])
    def test_wrong_grid_rejected(self):
        p=replace(self.p,grid=np.zeros_like(self.p.grid));_,_,j=propose(p,"paint")
        with self.assertRaises(ValueError):propose_mesh(self.m,self.s,p,j)
    def test_nub_preview(self):
        self.assertEqual(self.r["status"],"unapproved_lattice_preview");self.assertFalse(self.r["authorized"]);np.testing.assert_array_equal(scan(self.c,self.s).grid,self.t)
    def test_exact_untouched_attrs(self):
        keep=self.r["retained_source_faces"];n=len(keep)
        np.testing.assert_array_equal(self.c.positions[:len(self.m.positions)],self.m.positions)
        np.testing.assert_array_equal(self.c.rgb[:len(self.m.rgb)],self.m.rgb)
        np.testing.assert_array_equal(self.c.faces[:n],self.m.faces[keep])
        np.testing.assert_array_equal(self.c.material[:n],self.m.material[keep]);self.assertTrue((self.c.material[n:]==-1).all())
        self.assertEqual(self.r["face_parent"][:n],keep)
    def test_bridge_preview(self):
        m,s,p,e,t,j,r,c,sc=self.op("bridge")
        self.assertEqual(len(r["overlay"]["removal_witness"]),2);self.assertIsNotNone(c);np.testing.assert_array_equal(scan(c,s).grid,t)
    def test_mixed_preview(self):
        m,s,p,e,t,j,r,c,sc=self.op("mixed")
        self.assertIsNotNone(c);np.testing.assert_array_equal(scan(c,s).grid,t)
    def test_protected_neighbor_geometry(self):
        m,s,p,e,t,j,r,c,sc=self.op("protected_neighbor")
        self.assertIsNone(c);self.assertIn("changed_face_touches_protected_or_outside_scope",r["guards"]);self.assertTrue(r["overlay"]["supported"])
    def test_tight_roi_geometry(self):
        *_,r,c,sc=self.op("tight_roi");self.assertIsNone(c);self.assertIn("changed_face_touches_protected_or_outside_scope",r["guards"])
    def test_coarse_arbitrary_overlay_only(self):
        *_,r,c,sc=self.op("non_lattice");self.assertIsNone(c);self.assertIn("non_lattice_overlay_only",r["guards"]);self.assertTrue(r["overlay"]["supported"])
    def test_unknown_pocket_unresolved(self):
        *_,r,c,sc=self.op("pocket");self.assertIsNone(c);self.assertEqual(r["guards"],["no_conditionally_supported_geometry"])
    def test_no_positive_range_no_add(self):
        *_,r,c,sc=self.op("nub",with_range=False);self.assertIsNone(c);self.assertTrue(r["overlay"]["unresolved"])
    def test_no_external_mask_no_removal(self):
        *_,r,c,sc=self.op("bridge",with_mask=False);self.assertIsNone(c);self.assertTrue(r["overlay"]["removal_unresolved"])
    def test_unavailable(self):
        *_,r,c,sc=self.op("nub","unavailable");self.assertIsNone(c);self.assertTrue(r["overlay"]["unresolved"])
    def test_bad_registry(self):
        q,r,t,_=self.ri
        with self.assertRaises(ValueError):propose_mesh(self.m,self.s,self.p,self.j,(q,r,t,"bad"),self.e)
    def test_invalid_open(self):
        m=replace(self.m,faces=self.m.faces[:-1],material=self.m.material[:-1])
        self.assertGreater(audit(m)["boundary"],0)
        with self.assertRaises(ValueError):scan(m,self.s)
    def test_duplicate_face(self):
        m=replace(self.m,faces=np.r_[self.m.faces,self.m.faces[:1]],material=np.r_[self.m.material,self.m.material[:1]])
        self.assertGreater(audit(m)["duplicate"],0)
        with self.assertRaises(ValueError):scan(m,self.s)
    def test_degenerate_face(self):
        f=self.m.faces.copy();f[0,1]=f[0,0];m=replace(self.m,faces=f)
        self.assertGreater(audit(m)["degenerate"],0)
        with self.assertRaises(ValueError):scan(m,self.s)
    def test_winding_flip(self):
        f=self.m.faces.copy();f[0]=f[0,::-1];m=replace(self.m,faces=f)
        self.assertGreater(audit(m)["winding"],0)
        with self.assertRaises(ValueError):scan(m,self.s)
    def test_inward_surface_unknown(self):
        m=replace(self.m,faces=self.m.faces[:,::-1].copy());sc=scan(m,self.s);self.assertFalse(sc.known.all())
        with self.assertRaises(ValueError):bind_packet(m,self.s,self.p)
    def test_corner_touch_vertex_nonmanifold(self):
        g=np.zeros((5,5,5),bool);g[1,1,1]=True;g[2,2,2]=True
        m=lattice_mesh(g,Grid((0.,0.,0.),1.,g.shape));self.assertGreater(audit(m)["bad_vertex_links"],0)
    def test_out_of_grid(self):
        with self.assertRaises(ValueError):scan(self.m,Grid((100.,100.,100.),1.,self.s.shape))
    def test_surface_center_unknown(self):
        m=box_mesh([3.5,4,4],[12,12,12]);s=Grid((0.,0.,0.),1.,(16,16,16));sc=scan(m,s);self.assertFalse(sc.known.all());self.assertTrue((~sc.known[3,4:12,4:12]).all())
    def test_boundary_lattice_certificate(self):
        self.assertIsNotNone(lattice_certificate(self.m,self.s,self.p.grid));g=self.p.grid.copy();g.flat[0]=True;self.assertIsNone(lattice_certificate(self.m,self.s,g))
    def test_tampered_candidate(self):
        c=replace(self.c,rgb=self.c.rgb.copy());c.rgb[0,0]^=1
        with self.assertRaises(ValueError):verify_preview(self.m,self.s,self.p,self.j,self.r,c,self.ri,self.e)
    def test_tampered_receipt(self):
        r=deepcopy(self.r);r["authorized"]=True;r.pop("sha256");r["sha256"]=digest(r)
        with self.assertRaises(ValueError):verify_preview(self.m,self.s,self.p,self.j,r,self.c,self.ri,self.e)
    def test_rollback_exact(self):
        b=rollback(self.m,self.s,self.p,self.j,self.r,self.c,self.ri,self.e);self.assertEqual(mesh_hash(b),mesh_hash(self.m))
    def test_preview_marker(self):
        with tempfile.TemporaryDirectory() as d:
            q=Path(d)/"preview.npz";write_mesh(q,self.c,self.r)
            with self.assertRaises(ValueError):read_mesh(q)
            self.assertEqual(mesh_hash(read_mesh(q,self.r)),mesh_hash(self.c))
            with self.assertRaises(FileExistsError):write_mesh(q,self.c,self.r)
    def test_obj_strict(self):
        with tempfile.TemporaryDirectory() as d:
            q=Path(d)/"display.obj";write_obj(q,self.c);m=read_mesh(q);np.testing.assert_array_equal(m.faces,self.c.faces);np.testing.assert_array_equal(m.positions,self.c.positions)
            q=Path(d)/"bad.obj";q.write_text("v 0 0 0\nvt 0 0\n")
            with self.assertRaises(ValueError):read_mesh(q)
    def test_visual_obj_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            q=Path(d)/"preview.obj";write_obj(q,self.c);verify_obj(q,self.c)
            q.write_text(q.read_text()+"# tampered\n")
            with self.assertRaises(ValueError):verify_obj(q,self.c)
            with self.assertRaises(ValueError):verify_obj(q,None)
    def test_resolution_gap(self):
        m=join([box_mesh([3,4,4],[7.1,10,10]),box_mesh([7.4,4,4],[12,10,10])])
        from scipy.ndimage import label
        a=scan(m,Grid((0.,0.,0.),1.,(16,16,16)));b=scan(m,Grid((0.,0.,0.),.25,(64,64,64)))
        self.assertEqual(label(a.grid)[1],1);self.assertEqual(label(b.grid)[1],2)
    def test_shared_corruption_can_preview_false_nub(self):
        m,s,p,e,t,_=fixture("false_nub",np.random.default_rng(345));_,_,j=propose(p,choose(p));q=plan(p,j,96,"occlusion_two")
        rs,reg=acquisition(p,j,q,t,"both_wrong");ri=(q,rs,reg,digest(reg))
        r,c,_=propose_mesh(m,s,p,j,ri,e);self.assertIsNone(c)
        candidate,_=verify(p,j);bad=Packet(p.grid,p.color,p.roi,p.protected,views(candidate,"B"))
        r,c,_=propose_mesh(m,s,p,j,ri,bad)
        self.assertIsNotNone(c);self.assertFalse(r["authorized"]);self.assertEqual(int((scan(c,s).grid&~t).sum()),1)
    def test_cli_bind_and_preview(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);write_mesh(d/"m.npz",self.m);write_json(d/"s.json",grid_dict(self.s));write_packet(d/"p.npz",self.p);write_packet(d/"e.npz",self.e);write_json(d/"j.json",self.j)
            q,r,t,h=self.ri;write_json(d/"q.json",q);write_json(d/"r.json",r);write_json(d/"t.json",t)
            base=["--mesh",str(d/"m.npz"),"--spec",str(d/"s.json")]
            main(["bind"]+base+["--template",str(d/"p.npz"),"--out",str(d/"bound")])
            args=base+["--packet",str(d/"bound/packet.npz"),"--journal",str(d/"j.json"),"--request",str(d/"q.json"),"--response",str(d/"r.json"),"--registry",str(d/"t.json"),"--expected-registry",h,"--external-mask",str(d/"e.npz")]
            main(["preview"]+args+["--out",str(d/"preview")])
            main(["verify"]+args+["--preview-dir",str(d/"preview")])
            main(["rollback"]+args+["--preview-dir",str(d/"preview"),"--out",str(d/"restored.npz")])
            self.assertEqual(mesh_hash(read_mesh(d/"restored.npz")),mesh_hash(self.m))
            with self.assertRaises(FileExistsError):main(["preview"]+args+["--out",str(d/"preview")])
if __name__=="__main__":unittest.main()
