#!/usr/bin/env python3
"""01: one room, two lamps, one floor pad. Step on the pad and the lit lamp goes out
while the other comes on. The lamps are CLiteBulb actors, so the script can switch them."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import rooms as R

STEM = 'lights01'

# the script side of the pad; user_dn lands after the generated handlers
TOGGLE = '''
extern CLiteBulb lampWarm;
extern CLiteBulb lampCold;
bool gWarm = true;

void toggleLamps()
{
    gWarm = !gWarm;
    lampWarm.activate(gWarm);
    lampCold.activate(!gWarm);
}
'''


def make_document():
    doc, sec = R.new_level(STEM, 'Two lamps and a pad that switches between them.',
                           hero=(0.0, 0.5, -12.0),
                           companions={'Winston': (-6, 0.5, -16), 'Egon': (-2, 0.5, -16),
                                       'Peter': (2, 0.5, -16), 'Ray': (6, 0.5, -16)},
                           section_lo=(-24, -2, -24), section_hi=(24, 20, 24))
    R.room(sec, 'room', -20, -20, 20, 20, 16)
    R.probe(doc, 'probe_room', 0, 6, 0)

    # warm on the west wall, cold on the east; only the warm one starts lit
    for name, x, rgb, on in (('lampWarm', -14.0, (255, 180, 100), True),
                             ('lampCold', 14.0, (110, 160, 255), False)):
        R.lamp_fixture(sec, name + '_fixture', x, 12.0, 0.0)
        R.bulb(doc, name, x, 12.0, 0.0, rgb, on=on)

    R.pad(sec, 'pad_mesh', 0.0, 4.0)
    R.trigger(doc, 'pad', 0.0, 2.0, 4.0, (4, 4, 4), once=False,
              on_enter=R.hero_only([{'block': 'run_dn', 'params': {'code': 'toggleLamps();'}}]))
    doc.settings['user_dn'] = TOGGLE
    return doc


if __name__ == '__main__':
    R.main(make_document, __doc__)
