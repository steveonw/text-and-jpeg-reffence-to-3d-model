"""Step 09A.1 public camera and comparison code. No fixture labels or truth reader."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

N = 64
# Signed, one-based axes in screen-right, screen-down, toward-eye order.
AXES = {'x+': (-3, -2, 1), 'x-': (3, -2, -1),
        'y+': (1, 3, 2), 'y-': (1, -3, -2),
        'z+': (1, -2, 3), 'z-': (-1, -2, -3)}


def pair(axis):
    return [axis+'+', axis+'-']


def calibration(view):
    def basis(a):
        return [int(a == j)-int(-a == j) for j in (1, 2, 3)]
    right, down, eye = map(basis, AXES[view])
    return dict(id=view, origin=[0]*3, centre_px=[N//2]*2, pixels_per_unit=N,
                right=right, down=down, toward_camera=eye)


def manifest(axis):
    return dict(projection='orthographic', image_size_px=[N, N], grid_order='xyz',
                cell_size=1/N, grid_min=[-.5]*3, views=list(map(calibration, pair(axis))))


def grid(path):
    a = np.load(path, allow_pickle=False)
    if a.shape != (N,)*3 or a.dtype != bool or not a.any():
        raise ValueError('Expected a nonempty 64 cubed Boolean candidate')
    return a


def project(a, view):
    """Exact first-hit boundary codes along orthographic pixel-center rays.

    Code k is the boundary at (k-32)/64 toward the eye. Zero means no hit.
    """
    right, down, eye = AXES[view]
    axes = (down, right, eye)
    rays = a.transpose([abs(t)-1 for t in axes])
    rays = np.flip(rays, axis=tuple(i for i, t in enumerate(axes) if t < 0))
    return np.where(rays.any(2), N - rays[:, :, ::-1].argmax(2), 0).astype('u1')


def images(depth):
    """Neutral relief shading, without a depth channel, shadows or hidden faces."""
    hit = depth > 0
    dy, dx = np.gradient(depth.astype(float))
    light = (1 + .42*dx + .56*dy) / np.sqrt(1 + dx*dx + dy*dy)
    gray = np.clip(np.rint(149 + 63*light), 70, 239)
    return {'mask': hit.astype('u1')*255, 'clay': np.where(hit, gray, 0).astype('u1')}


def save_views(folder, a, axis):
    folder.mkdir(parents=True, exist_ok=True)
    write(folder/'cameras.json', manifest(axis))
    for view in pair(axis):
        for kind, image in images(project(a, view)).items():
            Image.fromarray(image).save(folder/f'{view}-{kind}.png')


def write(path, data):
    path.write_bytes((json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n').encode())


def digest(folder):
    """Identify payloads by relative names and bytes, independent of case path."""
    h = sha256()
    for p in sorted(folder.rglob('*')):
        if p.is_symlink() or not p.is_file():
            raise ValueError('Expected only regular files in a flat case directory')
        h.update(p.name.encode()+b'\0'+sha256(p.read_bytes()).digest())
    return h.hexdigest()


def packet_axis(folder):
    """Validate the full set of filenames before reading or hashing any bytes."""
    files = list(folder.iterdir())
    if folder.is_symlink() or len(files) != 6 or any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError('Inspector input must contain exactly six regular files')
    names = {p.name for p in files}
    for axis in 'xyz':
        expected = {'candidate.npy', 'cameras.json'} | {
            f'{v}-{k}.png' for v in pair(axis) for k in ('mask', 'clay')}
        if names == expected:
            return axis
    raise ValueError('Unexpected observation files')


def packet_digest(folder):
    packet_axis(folder)
    return digest(folder)


def read_packet(folder, *, allow_unknown=False):
    """Read one public packet. Optionally reserve mask value 128 for unavailable rays."""
    folder = Path(folder)
    axis = packet_axis(folder)
    if json.loads((folder/'cameras.json').read_bytes()) != manifest(axis):
        raise ValueError('Invalid calibration or incomplete camera group')
    a = grid(folder/'candidate.npy')
    observations = {}
    for view in pair(axis):
        source = {}
        for k in ('mask', 'clay'):
            with Image.open(folder/f'{view}-{k}.png') as im:
                if im.format != 'PNG' or im.mode != 'L' or im.size != (N, N):
                    raise ValueError('Invalid fixture observation')
                source[k] = np.array(im)
        valid = (0, 128, 255) if allow_unknown else (0, 255)
        if not np.isin(source['mask'], valid).all() or not np.array_equal(
                source['mask'] == 255, source['clay'] > 0):
            raise ValueError('Inconsistent mask and clay support')
        observations[view] = source
    return axis, a, observations


def observe(folder):
    """Only compare what is supplied. An exact match does not certify correctness."""
    axis, a, observations = read_packet(folder)
    rows = {}
    for view, source in observations.items():
        prediction = images(project(a, view))
        rows[view] = {k: int(np.count_nonzero(source[k] != prediction[k])) for k in source}
    different = any(n for r in rows.values() for n in r.values())
    return dict(status='disagreement' if different else 'compatible', changed_pixels=rows)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Compare one isolated inspector packet')
    parser.add_argument('packet', type=Path)
    print(json.dumps(observe(parser.parse_args().packet), indent=2))
