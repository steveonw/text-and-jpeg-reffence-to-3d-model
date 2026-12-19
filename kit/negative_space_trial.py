"""Deterministic NS.1 synthetic counterexamples. No private references or scoring data."""
import argparse
import json
from pathlib import Path
import numpy as np
from negative_space import (
    cutout, mask_labels, project_labels, fuse_rays, volume_states,
    UNKNOWN, OBSERVED_EMPTY, CANDIDATE_SURFACE, INFERRED_EMPTY,
)


def run():
    bg = np.array([230, 230, 230])
    base = np.broadcast_to(bg, (128, 128, 3)).copy().astype(np.uint8)
    base[16:112, 16:112] = [45, 80, 125]
    y, x = np.indices(base.shape[:2])
    region = (x-64)**2 + (y-64)**2 <= 18**2
    rng = np.random.default_rng(84)
    rows = []
    for name, value, empty in (
        ("exact gap", bg, True), ("exact-gray paint", bg, False),
        ("near-gray shading", bg-2, False), ("offset background gap", bg-2, True),
        ("noisy gap", None, True),
    ):
        img = base.copy()
        if value is None:
            img[region] = np.clip(bg+rng.integers(-2, 3, (region.sum(), 3)), 0, 255)
        else:
            img[region] = value
        truth = np.zeros(region.shape, bool)
        truth[16:112, 16:112] = True
        if empty:
            truth[region] = False
        a, b = cutout(img, bg), cutout(img, bg, "flat-render")
        c = cutout(img, bg, "explicit-mask", trusted_mask=truth)
        rows.append(dict(case=name, region_pixels=int(region.sum()), true_empty=empty,
                         legacy_open=int((region & ~a.candidate).sum()),
                         flat_render_open=int((region & ~b.candidate).sum()),
                         explicit_mask_open=int((region & ~c.candidate).sum()),
                         rgb_observed_labels=int(np.count_nonzero(b.labels)),
                         flat_added=int(b.added.sum())))
    # Grid of projected coordinates crosses the frame; no background pixels.
    y, x = np.indices((12, 12))
    uv = np.stack((x-4, y-4), axis=-1)
    labels = mask_labels(np.ones((4, 4), bool))
    votes = project_labels(uv, labels)
    rays = fuse_rays([votes], votes.shape)
    # A visible model surface is a prediction, and the unknown cells outside
    # the camera are preserved as candidates without evidence.
    out = volume_states(rays, rays.hull, candidate_visible=rays.hull)
    state = dict(total_cells=int(votes.size), in_frame=int(rays.available.sum()),
                 unseen=int((~rays.available).sum()), seen_empty=int(rays.observed_empty.sum()),
                 unseen_still_unknown=int(((~rays.available) & (out.labels == UNKNOWN)).sum()),
                 candidate_surface=int((out.labels == CANDIDATE_SURFACE).sum()))
    return dict(schema="negative-space-ns1-v1", synthetic_cutouts=rows, cropped_ray_fixture=state)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    p = Path(a.output); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(run(), sort_keys=True, indent=2) + "\n")
