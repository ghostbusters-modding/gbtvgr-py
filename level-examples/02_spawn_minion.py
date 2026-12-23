#!/usr/bin/env python3
"""02: a lit room with a pad that spawns a marshmallow mini at the far end, one per
step. spawnCharacter reuses a dormant mini parked under the floor, so four can be up at once."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import rooms as R

STEM = 'spawn02'


def make_document():
    doc, sec = R.new_level(STEM, 'Step on the pad to spawn a marshmallow mini.',
                           hero=(0.0, 0.5, -14.0),
                           companions={'Winston': (-6, 0.5, -17), 'Egon': (-2, 0.5, -17),
                                       'Peter': (2, 0.5, -17), 'Ray': (6, 0.5, -17)},
                           section_lo=(-24, -20, -24), section_hi=(24, 20, 24))
    R.room(sec, 'room', -20, -20, 20, 20, 16)
    R.lamp_fixture(sec, 'lamp_fixture', 0.0, 12.0, 0.0)
    R.set_light(doc, 'lamp', 0.0, 12.0, 0.0, radius=40.0)
    R.probe(doc, 'probe_room', 0, 6, 0)

    R.spawner(doc, 'sp_mini', 0.0, 14.0, R.MINI[0])
    R.stock(doc, R.MINI, 4, -6.0, -12.0, 0.0)

    R.pad(sec, 'pad_mesh', 0.0, -6.0)
    R.trigger(doc, 'pad', 0.0, 2.0, -6.0, (4, 4, 4), once=False,
              on_enter=R.hero_only([R.spawn('sp_mini', R.MINI),
                                    {'block': 'display_message',
                                     'params': {'text': 'A mini appears.', 'seconds': 2}}]))
    return doc


if __name__ == '__main__':
    R.main(make_document, __doc__)
