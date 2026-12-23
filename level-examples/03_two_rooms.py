#!/usr/bin/env python3
"""03: two rooms joined by a corridor, a pad in each. Stepping on one pad spawns a grave
fiend in the other room, so the fight always comes to you through the doorway."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import rooms as R

STEM = 'rooms03'
DOOR = [(-4.0, 4.0, 10.0)]          # 8 ft wide, 10 ft high, centred on z = 0


def make_document():
    doc, sec = R.new_level(STEM, 'Two rooms: each pad sends a fiend into the other one.',
                           hero=(-25.0, 0.5, -10.0),
                           companions={'Winston': (-32, 0.5, -13), 'Egon': (-28, 0.5, -13),
                                       'Peter': (-22, 0.5, -13), 'Ray': (-18, 0.5, -13)},
                           section_lo=(-44, -20, -19), section_hi=(44, 20, 19))
    doc.nav.props['cell'] = 3.0          # the 8 ft corridor needs cells narrower than it
    R.room(sec, 'roomA', -40, -15, -10, 15, 16, doors={'e': DOOR})
    R.room(sec, 'hall', -10, -4, 10, 4, 10, open_sides=('e', 'w'))
    R.room(sec, 'roomB', 10, -15, 40, 15, 16, doors={'w': DOOR})
    for name, x in (('lampA', -25.0), ('lampB', 25.0)):
        R.lamp_fixture(sec, name + '_fixture', x, 12.0, 0.0)
        R.set_light(doc, name, x, 12.0, 0.0, radius=30.0)
        R.probe(doc, 'probe_' + name, x, 6, 0)
    R.set_light(doc, 'lampHall', 0.0, 8.0, 0.0, radius=16.0, color=(200, 210, 255))

    R.spawner(doc, 'sp_A', -25.0, 10.0, R.FIEND[0])
    R.spawner(doc, 'sp_B', 25.0, 10.0, R.FIEND[0])
    R.stock(doc, R.FIEND, 3, -34.0, -12.0, -10.0)

    # each pad spawns into the OTHER room
    for pad, x, target in (('padA', -25.0, 'sp_B'), ('padB', 25.0, 'sp_A')):
        R.pad(sec, pad + '_mesh', x, -4.0)
        R.trigger(doc, pad, x, 2.0, -4.0, (4, 4, 4), once=False,
                  on_enter=R.hero_only([R.spawn(target, R.FIEND),
                                        {'block': 'display_message',
                                         'params': {'text': 'Something stirs next door.', 'seconds': 2}}]))
    return doc


if __name__ == '__main__':
    R.main(make_document, __doc__)
