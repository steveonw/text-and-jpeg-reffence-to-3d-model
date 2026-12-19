"""End-to-end CLI policy and audit tests with a small synthetic orthographic view."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image

KIT = Path(__file__).resolve().parents[1] / "kit"


class CutoutCLI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.imgs = self.root/"imgs"; self.imgs.mkdir()
        self.masks = self.root/"masks"; self.masks.mkdir()
        self.out = self.root/"out"; self.out.mkdir()
        rgb = np.full((128,128,3),230,np.uint8); rgb[16:112,16:112]=[45,80,125]
        rgb[48:80,48:80]=228
        Image.fromarray(rgb).save(self.imgs/"R2-01.png")
        self.mask = np.zeros((128,128),np.uint8); self.mask[16:112,16:112]=255
        self.mask[48:80,48:80]=0
        Image.fromarray(self.mask).save(self.masks/"R2-01.mask.png")
        self.cams = self.root/"cams.json"
        self.cams.write_text(json.dumps(dict(background_rgb=[230]*3,views=[
            dict(id="R2-01",origin=[0,0,0],right=[1,0,0],down=[0,-1,0],
                 toward_camera=[0,0,1],centre_px=[64,64],pixels_per_unit=100)
        ])))
        self.args = [sys.executable,str(KIT/"r2_carve.py"),"--imgs",str(self.imgs),
                     "--cams",str(self.cams),"--outdir",str(self.out),"--carve","1",
                     "--colour","1","--box=-.6,.6,-.6,.6,-.1,.1","--vs",".04",
                     "--tol","0","--miss","0","--keep","all"]

    def invoke(self,name,*args,ok=True):
        r=subprocess.run(self.args+["--out",name]+list(args),capture_output=True,text=True,
                         timeout=30,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))
        if ok: self.assertEqual(r.returncode,0,r.stderr)
        else: self.assertNotEqual(r.returncode,0)
        return r

    def test_default_and_flat_audit_and_explicit(self):
        self.invoke("legacy")
        self.assertFalse((self.out/"legacy_cutout").exists())
        self.invoke("legacy_audit","--cutout-audit")
        self.assertEqual((self.out/"legacy_occ.npy").read_bytes(),
                         (self.out/"legacy_audit_occ.npy").read_bytes())
        self.invoke("flat","--cutout-policy","flat-render")
        self.invoke("mask","--cutout-policy","explicit-mask","--cutout-mask-dir",str(self.masks))
        for name in ("legacy_audit","flat","mask"):
            directory=self.out/(name+"_cutout")
            manifest=json.loads((directory/"manifest.json").read_text())
            with np.load(directory/"R2-01.npz") as p:
                r=manifest["records"]["R2-01"]
                self.assertEqual(r["labeled_pixels"],np.count_nonzero(p["pixel_labels"]))
                self.assertEqual(r["added"],int(p["added"].sum()))
                self.assertEqual(r["removed"],int(p["removed"].sum()))
                self.assertTrue(r["legacy_available"])
                if name=="flat":
                    self.assertTrue(p["candidate"][48:80,48:80].all())
                    self.assertFalse(p["pixel_labels"].any())
                elif name=="mask":
                    np.testing.assert_array_equal(p["candidate"],self.mask==255)
                    self.assertEqual(r["labeled_pixels"],self.mask.size)
                    self.assertTrue(r["explicit_mask_sha256"])
                else:
                    self.assertFalse(p["pixel_labels"].any())
        self.assertGreater(np.unpackbits(np.load(self.out/"flat_occ.npy")).sum(),
                           np.unpackbits(np.load(self.out/"mask_occ.npy")).sum())

    def test_wrong_policy_missing_mask_and_nonbinary_mask_rejected(self):
        self.invoke("missing","--cutout-policy","explicit-mask",ok=False)
        self.invoke("unused","--cutout-mask-dir",str(self.masks),ok=False)
        self.mask[1,1]=127
        Image.fromarray(self.mask).save(self.masks/"R2-01.mask.png")
        self.invoke("bad","--cutout-policy","explicit-mask","--cutout-mask-dir",str(self.masks),ok=False)

    def test_audit_refuses_nonempty_folder(self):
        self.invoke("same","--cutout-policy","flat-render")
        old=(self.out/"same_cutout/manifest.json").read_bytes()
        self.invoke("same","--cutout-policy","flat-render",ok=False)
        self.assertEqual((self.out/"same_cutout/manifest.json").read_bytes(),old)


if __name__ == "__main__":
    unittest.main()
