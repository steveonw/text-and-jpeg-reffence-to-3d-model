import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import tempfile,unittest,json
from pathlib import Path
import numpy as np
from mesh_appearance_cli import main,write_mesh,read_mesh
from mesh_appearance import digest
from test_mesh_appearance import box,front_faces,guide


class CLI(unittest.TestCase):
    def test_roundtrip_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);m=box();write_mesh(p/'source.npz',m);np.save(p/'faces.npy',front_faces(m))
            args=['refine',str(p/'source.npz'),str(p/'faces.npy'),str(p/'refine'),'--max-edge','.15']
            main(args);after=read_mesh(p/'refine/after.npz');self.assertNotEqual(digest(after),digest(m))
            with self.assertRaises(FileExistsError):main(args)
            g=guide();np.savez(p/'image.npz',rgb=g.rgb,valid=g.valid);(p/'guides.json').write_text(json.dumps([dict(name=g.name,arrays='image.npz',origin=g.origin,right=g.right,down=g.down,toward=g.toward,scale=g.scale,centre=g.centre)]))
            np.save(p/'verts.npy',np.isclose(after.positions[:,2],.5))
            main(['paint',str(p/'refine/after.npz'),str(p/'verts.npy'),str(p/'paint'),'--guides',str(p/'guides.json')])
            actual=read_mesh(p/'paint/after.npz');self.assertTrue(np.array_equal(actual.positions,after.positions))
            main(['rollback',str(p/'paint'),str(p/'undo.npz')]);self.assertEqual(digest(read_mesh(p/'undo.npz')),digest(after))
            main(['rollback',str(p/'refine'),str(p/'undo2.npz')]);self.assertEqual(digest(read_mesh(p/'undo2.npz')),digest(m))
            np.save(p/'refine/parent_face.npy',np.zeros(1,int))
            with self.assertRaisesRegex(ValueError,'provenance'):main(['rollback',str(p/'refine'),str(p/'bad.npz')])
            self.assertFalse((p/'bad.npz').exists())
            write_mesh(p/'paint/after.npz',after)
            with self.assertRaisesRegex(ValueError,'changed'):main(['rollback',str(p/'paint'),str(p/'bad.npz')])
            self.assertFalse((p/'bad.npz').exists())
