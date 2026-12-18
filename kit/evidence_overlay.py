"""Render the inspection sheet using only public images and their evidence maps."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK, SUB = '#132f3d', '#446371'
COLORS = {'excess': '#00756b', 'possible_missing': '#ca4617', 'conflict': '#a12167',
          'unobserved': '#d9b660', 'relief': '#5943ae'}


def rgb(color):
    return tuple(bytes.fromhex(color[1:]))


def image_panel(gray):
    bg, shade = np.array(rgb('#edf3f4')), np.array(rgb('#98b7c0'))
    return np.where(gray[..., None] > 0, shade * (gray[..., None]/212.), bg).astype('u1')


def marks(report, panel):
    source, predicted, states, relief = panel
    pic = image_panel(predicted['clay'])
    for code, name in report['cell_codes'].items():
        if name in COLORS:
            pic[states == int(code)] = rgb(COLORS[name])
    pic[relief] = rgb(COLORS['relief'])
    return pic


def overlay(report, panels):
    canvas = Image.new('RGB', (1260, 928), 'white')
    pen = ImageDraw.Draw(canvas)

    def text(x, y, s, size=20, color=INK):
        try:
            font = ImageFont.truetype('DejaVuSans.ttf', size)
        except OSError:
            try:
                font = ImageFont.load_default(size=size)
            except TypeError:
                font = ImageFont.load_default()
        pen.text((x, y), s, font=font, fill=color)

    def line(y):
        pen.line((36, y, 1224, y), fill='#cadade', width=2)

    rays = report['rays']
    text(36, 26, 'Ray evidence', 35)
    text(36, 79, 'Two opposing cameras    /    One direction group    /    4,096 distinct rays', 20, SUB)
    status = {'compatible_unresolved': 'Compatible, hidden cells unresolved',
              'conflicting_observations': 'Conflicting masks',
              'silhouette_disagreement': 'Outline disagreement',
              'incomplete_observation': 'Incomplete observation',
              'relief_disagreement': 'Relief disagreement'}
    text(725, 36, status[report['status']], 24, '#00645e')
    line(122)
    for x, s in zip([36, 330, 624, 925], ['Source relief', 'Candidate', 'Evidence', 'Unique rays']):
        text(x, 145, s, 23)
    for row, (view, data) in enumerate(panels.items()):
        y = 191 + 315*row
        source, predicted, _, _ = data
        ref = image_panel(source['clay'])
        ref[source['mask'] == 128] = rgb(COLORS['unobserved'])
        for x, picture in zip((36, 330, 624), (ref, image_panel(predicted['clay']), marks(report, data))):
            tile = Image.fromarray(picture).resize((268, 268), Image.Resampling.NEAREST)
            canvas.paste(tile, (x, y))
        text(36, y+272, 'Camera '+view, 18, SUB)
        text(330, y+272, 'Same calibration', 18, SUB)
        text(624, y+272, 'Camera '+view, 18, SUB)
    labels = [('excess', 'Excess'), ('possible_missing', 'Possible loss'),
              ('conflict', 'Conflict'), ('unobserved', 'No observation'), ('relief', 'Relief change')]
    for i, (code, name) in enumerate(labels):
        y = 203 + i*49
        pen.rectangle((927, y+4, 944, y+21), fill=COLORS[code])
        text(959, y, name, 19)
        count = report['relief_rays'] if code == 'relief' else rays[code]
        text(1157, y, f'{count:,}', 19)
    text(925, 476, 'What is known', 22)
    text(925, 525, f"{report['cells']['excess']:,} occupied cells", 20, COLORS['excess'])
    text(925, 556, 'cross empty source rays.', 18, SUB)
    text(925, 612, f"{report['single_view_rays']:,} rays have one view.", 18, SUB)
    text(925, 667, 'A foreground hit leaves', 18)
    text(925, 697, 'individual cell positions', 18)
    text(925, 727, 'unresolved.', 18)
    line(825)
    text(36, 846, 'A relief change compares brightness on shared foreground. It supplies no measured depth.', 20)
    text(36, 884, 'Candidate SHA-256    '+report['candidate_sha256'], 16, SUB)
    return canvas
