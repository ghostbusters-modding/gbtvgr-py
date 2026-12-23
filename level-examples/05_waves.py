#!/usr/bin/env python3
"""05: an arena run by a script thread. The pad starts wave one (three minis); clearing it
brings wave two (two fiends); clearing that lights a green lamp and saves a checkpoint."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import rooms as R

STEM = 'waves05'

# blocks cover the pad; the waves need a loop, so they live in plain Dante
WAVES = r'''
extern "bool isActorGroupDead(@CActorGroup)";
extern "void wait(float)";
extern CSpawn sp_west;
extern CSpawn sp_east;
extern CLiteBulb lampClear;
CActorGroup gWave;

void spawnInto(@CSpawn s, String cls, String cit)
{
    SSpawnInfo si;
    si.classTypeName = cls;
    si.citFilename = cit;
    si.variantName = "standard";
    @CCharacter c = s.spawnCharacter(si);
    if (c != null) {
        c.setVictimUponSpawn(Ghostbuster0);
        gWave.add(c);
    }
}

// the first second covers the spawn-in, when a fresh group can still read as dead
void waitForClear()
{
    wait(1.0);
    while (!isActorGroupDead(gWave)) {
        idle();
    }
}

void waveThread()
{
    spawnInto(sp_west, "CScuttler", "scuttler\\Mini.cit");
    spawnInto(sp_east, "CScuttler", "scuttler\\Mini.cit");
    wait(1.5);
    spawnInto(sp_west, "CScuttler", "scuttler\\Mini.cit");
    waitForClear();
    displayMessage(eHudMessage_ObjectivesUpdated, "Wave two: fiends.", 3.0);
    wait(2.0);
    spawnInto(sp_west, "CBiped", "Biped1\\Fiend_Grave.cit");
    spawnInto(sp_east, "CBiped", "Biped1\\Fiend_Grave.cit");
    waitForClear();
    lampClear.activate(true);
    displayMessage(eHudMessage_ObjectivesUpdated, "Arena clear.", 4.0);
    saveCheckpoint("Arena clear");
}
'''


def make_document():
    doc, sec = R.new_level(STEM, 'Step on the pad to start two waves.',
                           hero=(0.0, 0.5, -18.0),
                           companions={'Winston': (-9, 0.5, -21), 'Egon': (-3, 0.5, -21),
                                       'Peter': (3, 0.5, -21), 'Ray': (9, 0.5, -21)},
                           section_lo=(-29, -20, -29), section_hi=(29, 24, 29))
    R.room(sec, 'arena', -25, -25, 25, 25, 20)
    for i, (x, z) in enumerate(((-16, -16), (16, -16), (-16, 16), (16, 16))):
        R.lamp_fixture(sec, 'lamp%d_fixture' % i, x, 14.0, z)
        R.set_light(doc, 'lamp%d' % i, x, 14.0, z, radius=26.0)
    R.lamp_fixture(sec, 'lampClear_fixture', 0.0, 16.0, 0.0, pole=False)
    R.bulb(doc, 'lampClear', 0.0, 15.0, 0.0, (90, 255, 120), on=False, reach=56.0)
    R.probe(doc, 'probe_arena', 0, 6, 0)

    R.spawner(doc, 'sp_west', -16.0, 18.0, 'CScuttler')
    R.spawner(doc, 'sp_east', 16.0, 18.0, 'CScuttler')
    R.stock(doc, R.MINI, 3, -20.0, -12.0, -20.0)
    R.stock(doc, R.FIEND, 2, 0.0, -12.0, -20.0)

    R.pad(sec, 'pad_mesh', 0.0, -10.0)
    R.trigger(doc, 'pad', 0.0, 2.0, -10.0, (4, 4, 4),
              on_enter=R.hero_only([
                  {'block': 'define_checkpoint', 'params': {'name': 'arena', 'text': 'Arena clear'}},
                  {'block': 'set_objective', 'params': {'text': 'Clear both waves.', 'short': 'Wave one'}},
                  {'block': 'run_dn', 'params': {'code': 'beginThread(waveThread, false);'}}]))
    doc.settings['user_dn'] = WAVES
    return doc


if __name__ == '__main__':
    R.main(make_document, __doc__)
