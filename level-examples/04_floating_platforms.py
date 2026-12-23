#!/usr/bin/env python3
"""04: no room at all. Four platforms float in the night sky, joined by two bridges and a
ramp. A trigger far below catches a fall and puts the hero back on the start platform."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import rooms as R

STEM = 'void04'
START = (0.0, 0.5, -4.0)

# (name, centre x, top y, centre z, width, depth)
PLATFORMS = [('start', 0, 0, 0, 20, 20), ('mid', 0, 0, 32, 16, 16),
             ('high', 36, 6, 32, 16, 16), ('goal', 36, 6, 68, 20, 20)]


def make_document():
    doc, sec = R.new_level(STEM, 'Cross the floating platforms. Falling puts you back at the start.',
                           hero=START,
                           companions={'Winston': (-6, 0.5, -7), 'Egon': (-2, 0.5, -7),
                                       'Peter': (2, 0.5, -7), 'Ray': (6, 0.5, -7)},
                           section_lo=(-30, -80, -30), section_hi=(70, 60, 100))
    doc.skybox.props['donor'] = 'cemetery1'
    doc.nav.props['cell'] = 2.0          # the 4 ft bridges need cells narrower than them

    for name, x, y, z, w, d in PLATFORMS:
        R.slab(sec, 'plat_' + name, x, y, z, w, d)
        # a lamp post on one corner of every platform
        lx, lz = x + w / 2.0 - 2.0, z - d / 2.0 + 2.0
        R.lamp_fixture(sec, name + '_lamp', lx, y + 10.0, lz)
        R.set_light(doc, name + '_light', lx, y + 10.0, lz, radius=26.0)
        R.probe(doc, 'probe_' + name, x, y + 5.0, z)
    R.slab(sec, 'bridge1', 0, 0, 17, 4, 14)                 # start -> mid, along z
    R.ramp(sec, 'ramp', 8, 0, 28, 6, 29, 35)                # mid -> high, climbing along x
    R.slab(sec, 'bridge2', 36, 6, 49, 4, 18)                # high -> goal, along z

    # the fall catcher: wide and far enough down that every drop ends in it
    R.trigger(doc, 'fall', 20.0, -50.0, 35.0, (160, 20, 180), once=False,
              on_enter=R.hero_only([{'block': 'warp_actor',
                                     'params': {'actor': 'Ghostbuster0', 'pos': list(START)}},
                                    {'block': 'display_message',
                                     'params': {'text': 'Back to the start.', 'seconds': 2}}]))
    R.pad(sec, 'goal_pad_mesh', 36.0, 70.0, y=6.0)
    R.trigger(doc, 'goal', 36.0, 8.0, 70.0, (4, 4, 4),
              on_enter=R.hero_only([{'block': 'display_message',
                                     'params': {'text': 'You crossed the void.', 'seconds': 4}}]))
    return doc


if __name__ == '__main__':
    R.main(make_document, __doc__)
