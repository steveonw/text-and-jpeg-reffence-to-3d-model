"""NS.1: evidence semantics and opt-in cutout policies, without private inputs."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
from negative_space import (
    cutout, legacy_cutout, mask_labels, project_labels, fuse_rays, volume_states,
    PIXEL_BACKGROUND, PIXEL_FOREGROUND, PIXEL_UNKNOWN,
    UNKNOWN, OBSERVED_EMPTY, INFERRED_EMPTY, CANDIDATE_SURFACE,
)
from negative_space_trial import run


def original(rgb, bg):
    fg = np.abs(rgb.astype(int) - bg).sum(2) > 9
    fg = ndimage.binary_opening(fg)
    lab, n = ndimage.label(fg)
    fg = lab == 1 + int(np.argmax(ndimage.sum(fg, lab, range(1, n + 1))))
    holes = ndimage.binary_fill_holes(fg) & ~fg
    hl, hn = ndimage.label(holes)
    small = np.isin(hl, 1 + np.nonzero(ndimage.sum(holes, hl, range(1, hn + 1)) < 40)[0])
    return fg | small


class Cutouts(unittest.TestCase):
    def setUp(self):
        self.bg = np.array([230]*3)
        self.rgb = np.full((64, 64, 3), 230, np.uint8)
        self.rgb[6:58, 6:58] = 50
        self.rgb[20:40, 20:40] = 228

    def test_legacy_array_equivalence(self):
        rng = np.random.default_rng(14)
        for i in range(15):
            img = self.rgb.copy()
            img[20:40, 20:40] = rng.integers(225, 235, (20, 20, 3), dtype=np.uint8)
            expected = original(img, self.bg)
            np.testing.assert_array_equal(legacy_cutout(img, self.bg), expected)
            np.testing.assert_array_equal(cutout(img, self.bg).candidate, expected)

    def test_no_holes(self):
        img = self.rgb.copy()
        img[20:40, 20:40] = 50
        b = cutout(img, self.bg, "flat-render")
        self.assertEqual(b.regions, ())
        self.assertFalse(b.added.any())

    def test_flat_render_adds_only(self):
        a, b = cutout(self.rgb, self.bg), cutout(self.rgb, self.bg, "flat-render")
        self.assertTrue(b.candidate[20:40, 20:40].all())
        self.assertFalse(a.candidate[20:40, 20:40].any())
        self.assertFalse(b.removed.any())
        np.testing.assert_array_equal(b.added, b.candidate & ~a.candidate)
        self.assertTrue(b.enclosed[20:40,20:40].all())
        self.assertFalse(b.labels.any())
        self.assertEqual(len(b.regions), 1)
        self.assertEqual(b.regions[0]["exact_background_share"], 0.)

    def test_exact_gray_does_not_certify_empty(self):
        img = self.rgb.copy()
        img[20:40,20:40] = self.bg
        b = cutout(img, self.bg, "flat-render")
        self.assertFalse(b.candidate[20:40,20:40].any())
        self.assertFalse(b.labels.any())
        self.assertEqual(b.regions[0]["exact_background_share"], 1.)

    def test_tiny_speck_retains_legacy_behavior(self):
        img = self.rgb.copy()
        img[20:40,20:40] = 50
        img[30:33,30:33] = self.bg
        self.assertTrue(cutout(img, self.bg).candidate[30:33,30:33].all())

    def test_explicit_mask_even_when_rgb_has_no_foreground(self):
        img = np.full_like(self.rgb, 230)
        mask = np.zeros(img.shape[:2], bool)
        mask[3:9, 4:12] = True
        p = cutout(img, self.bg, "explicit-mask", trusted_mask=mask)
        np.testing.assert_array_equal(p.candidate, mask)
        self.assertFalse(p.legacy_available)
        np.testing.assert_array_equal(p.labels, mask_labels(mask))
        p.candidate[:] = False
        self.assertTrue(mask.any())

    def test_explicit_can_retain_disconnected_material(self):
        mask = np.zeros(self.rgb.shape[:2], bool)
        mask[1:4,1:4] = True
        mask[12:28,12:28] = True
        p = cutout(self.rgb, self.bg, "explicit-mask", trusted_mask=mask)
        np.testing.assert_array_equal(p.candidate, mask)
        self.assertTrue(p.removed.any())
        self.assertTrue(p.legacy_available)

    def test_bad_explicit_configuration(self):
        mask = np.ones(self.rgb.shape[:2], bool)
        for policy, trusted in [("explicit-mask", None), ("legacy", mask),
                                ("flat-render", mask), ("explicit-mask", mask.astype(int)),
                                ("explicit-mask", mask[:-1]), ("magic", None)]:
            with self.subTest(policy=policy):
                with self.assertRaises(ValueError):
                    cutout(self.rgb, self.bg, policy, trusted_mask=trusted)

    def test_bad_rgb_background(self):
        for rgb,bg in [(self.rgb.astype(float),self.bg),(self.rgb[:,:,:2],self.bg),
                       (self.rgb,[1.,2.,3.]),(self.rgb,[230,230,256])]:
            with self.assertRaises(ValueError):
                cutout(rgb,bg)

    def test_paired_indistinguishable_cases_and_regressions(self):
        d = run()["synthetic_cutouts"]
        self.assertEqual([x["legacy_open"] for x in d], [1009]*5)
        self.assertEqual([x["flat_render_open"] for x in d], [1009,1009,0,0,0])
        self.assertEqual([x["explicit_mask_open"] for x in d], [1009,0,0,1009,1009])
        self.assertTrue(all(x["rgb_observed_labels"] == 0 for x in d))

    def test_no_input_mutation(self):
        rgb = self.rgb.copy()
        before = rgb.copy()
        cutout(rgb, self.bg, "flat-render")
        np.testing.assert_array_equal(rgb, before)


class Evidence(unittest.TestCase):
    def test_mask_availability(self):
        a = np.array([[False, True],[True,False]])
        valid = np.array([[True,False],[True,False]])
        np.testing.assert_array_equal(mask_labels(a, available=valid), [[1,0],[2,0]])

    def test_crop_and_behind_camera_and_nonfinite(self):
        labels = np.array([[1,2],[2,1]], np.uint8)
        uv = np.array([[0,0],[1,0],[-1,0],[2,0],[np.nan,1],
                       [np.inf,0],[1e200,0],[0,1]])
        valid = np.array([True]*7+[False])
        np.testing.assert_array_equal(project_labels(uv,labels,valid=valid), [1,2,0,0,0,0,0,0])

    def test_rounding_is_explicit(self):
        labels = np.array([[1,2]], np.uint8)
        uv = np.array([[.8,0],[-.4,0]])
        np.testing.assert_array_equal(project_labels(uv,labels), [1,0])
        np.testing.assert_array_equal(project_labels(uv,labels,rounding="nearest"), [2,1])

    def test_bad_pixel_labels_or_projection(self):
        for labels in (np.array([[3]]), np.array([[1.]]), np.zeros((1,1,1),int)):
            with self.assertRaises(ValueError):
                project_labels([[0,0]], labels)
        with self.assertRaises(ValueError):
            project_labels([[0,0]], [[1]],valid=np.array([1]))
        with self.assertRaises(ValueError):
            project_labels([[0,0]], [[1]],rounding="magic")

    def test_empty_camera_set_is_unknown(self):
        r = fuse_rays([], (2,3,4))
        self.assertFalse(r.available.any())
        self.assertTrue(r.hull.all())
        s = volume_states(r,r.hull,candidate_visible=r.hull)
        self.assertTrue((s.labels == UNKNOWN).all())

    def test_crop_is_not_empty_even_with_visible_candidate(self):
        d = run()["cropped_ray_fixture"]
        self.assertEqual(d["unseen"],128)
        self.assertEqual(d["seen_empty"],0)
        self.assertEqual(d["unseen_still_unknown"],128)
        self.assertEqual(d["candidate_surface"],16)

    def test_background_along_any_ray_excludes_cell(self):
        r = fuse_rays([np.array([0,1,2,2]),np.array([0,2,1,0])], (4,))
        np.testing.assert_array_equal(r.hull, [1,0,0,1])
        np.testing.assert_array_equal(r.foreground, [0,1,1,1])
        np.testing.assert_array_equal(r.background, [0,1,1,0])

    def test_candidate_surface_is_not_verified_solid(self):
        r = fuse_rays([np.array([2,0,1])], (3,))
        model = np.array([1,1,1], bool)
        before = model.copy()
        s = volume_states(r,model,candidate_visible=model)
        np.testing.assert_array_equal(s.labels,[CANDIDATE_SURFACE,UNKNOWN,OBSERVED_EMPTY])
        np.testing.assert_array_equal(s.candidate_conflict,[0,0,1])
        np.testing.assert_array_equal(model,before)

    def test_inferred_empty_only_with_available_observation(self):
        r = fuse_rays([np.array([2,0,1])],(3,))
        model = np.zeros(3,bool)
        s=volume_states(r,model,inferred_empty=np.ones(3,bool))
        np.testing.assert_array_equal(s.labels,[INFERRED_EMPTY,UNKNOWN,OBSERVED_EMPTY])
        np.testing.assert_array_equal(volume_states(r,model).labels,[UNKNOWN,UNKNOWN,OBSERVED_EMPTY])

    def test_reject_inconsistent_candidate_hypotheses(self):
        r=fuse_rays([np.array([1,2])],(2,))
        model=np.array([1,0],bool)
        with self.assertRaises(ValueError):
            volume_states(r,model,inferred_empty=model)
        with self.assertRaises(ValueError):
            volume_states(r,model,candidate_visible=~model)

    def test_bad_fusion_inputs(self):
        for votes in ([np.array([3])],[np.array([1,2])],[np.array([1.])]):
            with self.assertRaises(ValueError):
                fuse_rays(votes,(1,))

    def test_report_repeatable(self):
        self.assertEqual(json.dumps(run(),sort_keys=True),json.dumps(run(),sort_keys=True))


if __name__ == "__main__":
    unittest.main()
