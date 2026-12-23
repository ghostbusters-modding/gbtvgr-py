#!/usr/bin/env python3
"""A hall leads into a boiler room. Crossing the doorway starts two batches of enemies.
Clearing them lights a green lamp and saves a checkpoint that restores the squad."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import lvlkit as K

STEM = 'boiler1'
FLOOR = 'library\\ts_floorstones'
WALL = 'library\\lib_tunnelstone'
METAL = 'hotel\\black_metal'
BULB_MAT = 'timessquare\\street_lightbulb'

HERO = (0.0, 0.5, -34.0)
SQUAD = {'Winston': (-4, 0.5, -38), 'Egon': (-1.5, 0.5, -38),
         'Peter': (1.5, 0.5, -38), 'Ray': (4, 0.5, -38)}
RESUME = {'Ghostbuster0': (0.0, 0.5, 30.0), 'Winston': (-4, 0.5, 26), 'Egon': (-1.5, 0.5, 26),
          'Peter': (1.5, 0.5, 26), 'Ray': (4, 0.5, 26)}
DOOR_PLANE_Z = 4.0      # the beat fires once the hero is past this plane

# Waves and the watcher need loops, so they are plain Dante. Do not redeclare what the
# generated header already declares (Ghostbuster0, getVector here, gTimeSlice).
LEVEL_DN = r'''
extern "bool isActorGroupDead(@CActorGroup)";
extern "void wait(float)";
extern "void rampHDRValues(float,float,float,float,float)";
extern CSpawn sp_left;
extern CSpawn sp_right;
extern CLiteBulb lampClear;
CActorGroup gWave;
int gResume = 0;

void onResume()
{
    gResume = 1;
}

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

// a fresh group can read as dead during the spawn-in, so the first second is skipped
void waitClear(float timeout)
{
    wait(1.0);
    while (!isActorGroupDead(gWave) && timeout > 0.0) {
        timeout = timeout - *gTimeSlice;
        idle();
    }
}

void waitPast(float z)
{
    for (; ; ) {
        Vector p = Ghostbuster0.getPos();
        if (p.z >= z) {
            return;
        }
        idle();
    }
}

void boilerFight()
{
    setCurrentObjective("Clear the boiler room.");
    displayMessage(eHudMessage_ObjectivesUpdated, "Clear the boiler room.", 4.0);
    spawnInto(sp_left, "CScuttler", "scuttler\\Mini.cit");
    spawnInto(sp_right, "CScuttler", "scuttler\\Mini.cit");
    wait(1.5);
    spawnInto(sp_left, "CScuttler", "scuttler\\Mini.cit");
    waitClear(60.0);
    wait(4.0);
    spawnInto(sp_left, "CBiped", "Biped1\\Fiend_Grave.cit");
    spawnInto(sp_right, "CBiped", "Biped1\\Fiend_Grave.cit");
    waitClear(90.0);
    lampClear.activate(true);
    displayMessage(eHudMessage_ObjectivesUpdated, "Boiler room clear.", 4.0);
    saveCheckpoint("Boiler room clear");
}

void levelThread()
{
    rampHDRValues(1.1, 1.0, 2.0, 1.1, 0.0);
    Ghostbuster0.setFlashlightMode(eFlashlightModeNormal);
    if (gResume == 1) {
        lampClear.activate(true);
        return;
    }
    waitPast(@@DOOR_PLANE_Z@@);
    boilerFight();
}
'''.replace('@@DOOR_PLANE_Z@@', '%.1f' % DOOR_PLANE_Z)


def warp_steps(points):
    return [{'block': 'warp_actor', 'params': {'actor': n, 'pos': list(p), 'orient': [0, 0, 0]}}
            for n, p in points.items()]


def make_document():
    doc, sec = K.new_level(STEM, 'Clear the boiler room.', hero=HERO, companions=SQUAD,
                           section_lo=(-30, -20, -46), section_hi=(30, 30, 52))
    doc.nav.props['cell'] = 3.0         # the cell must be narrower than the 8 ft doorway

    K.room(sec, 'hall', -10, -42, 10, 0, 14, FLOOR, WALL, doors={'n': [(-4, 4, 10)]})
    K.room(sec, 'boiler', -26, 0, 26, 48, 22, FLOOR, WALL, doors={'s': [(-4, 4, 10)]})
    K.block(sec, 'boiler_a', -18, 0, 20, -10, 12, 30, METAL)
    K.block(sec, 'boiler_b', 10, 0, 20, 18, 12, 30, METAL)

    for i, z in enumerate((-32, -12)):
        K.set_light(doc, 'hall_lamp%d' % i, 0.0, 12.0, z, radius=22.0)
    for i, (x, z) in enumerate(((-16, 8), (16, 8), (-16, 40), (16, 40))):
        K.set_light(doc, 'boiler_lamp%d' % i, x, 18.0, z, radius=28.0, color=(255, 200, 150))
    K.probe(doc, 'probe_hall', 0, 6, -20)
    K.probe(doc, 'probe_boiler', 0, 8, 24)
    K.block(sec, 'lampClear_fixture', -0.8, 19.4, 23.2, 0.8, 20.6, 24.8, BULB_MAT, collide=False)
    K.bulb(doc, 'lampClear', 0.0, 19.0, 24.0, (90, 255, 120), on=False, reach=56.0)

    K.spawner(doc, 'sp_left', -20.0, 42.0, 'CScuttler')
    K.spawner(doc, 'sp_right', 20.0, 42.0, 'CScuttler')
    # dormant stock stays invisible; the spawn gate wants it on nav all the same
    K.stock(doc, K.MINI, 3, -8.0, 0.5, -41.0)
    K.stock(doc, K.FIEND, 2, 4.0, 0.5, -41.0)

    # the generated main() is an idle loop, so a short timer is the level-start hook
    K.state_trigger(doc, 'start', {'block': 'timer', 'params': {'seconds': 0.5}}, [
        {'block': 'define_checkpoint', 'params': {'name': 'boiler', 'text': 'Boiler room clear'}},
        K.dn('beginThread(levelThread, false);')])
    # the engine does not move anyone on a checkpoint load, so the restore warps the squad
    K.state_trigger(doc, 'resume', {'block': 'checkpoint_loaded', 'params': {'checkpoint': 'boiler'}},
                    [K.dn('onResume();')] + warp_steps(RESUME))
    doc.settings['user_dn'] = LEVEL_DN
    return doc


if __name__ == '__main__':
    K.main(make_document, __doc__, 'BoilerRoom')
