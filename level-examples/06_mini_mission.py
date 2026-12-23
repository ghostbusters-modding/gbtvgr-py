#!/usr/bin/env python3
"""06: a short mission through three rooms. The lamp in the middle room dies as you enter
and two fiends ambush you in the dark; beat them, then trap the ghost in the vault."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import rooms as R

STEM = 'mission06'
DOOR = [(-4.0, 4.0, 10.0)]

BEATS = r'''
extern "bool isActorGroupDead(@CActorGroup)";
extern "void wait(float)";
extern CSpawn sp_dark1;
extern CSpawn sp_dark2;
extern CSpawn sp_vault;
extern CLiteBulb lampDark;
CActorGroup gFoes;

void spawnFoe(@CSpawn s, String cls, String cit)
{
    SSpawnInfo si;
    si.classTypeName = cls;
    si.citFilename = cit;
    si.variantName = "standard";
    @CCharacter c = s.spawnCharacter(si);
    if (c != null) {
        c.setVictimUponSpawn(Ghostbuster0);
        gFoes.add(c);
    }
}

void waitForClear()
{
    wait(1.0);
    while (!isActorGroupDead(gFoes)) {
        idle();
    }
}

void ambushThread()
{
    lampDark.activate(false);
    Ghostbuster0.setFlashlightMode(eFlashlightModeNormal);
    displayMessage(eHudMessage_ObjectivesUpdated, "The lights die.", 3.0);
    wait(1.0);
    spawnFoe(sp_dark1, "CBiped", "Biped1\\Fiend_Grave.cit");
    spawnFoe(sp_dark2, "CBiped", "Biped1\\Fiend_Grave.cit");
    waitForClear();
    lampDark.activate(true);
    setCurrentObjective("Go through to the vault.");
    displayMessage(eHudMessage_ObjectivesUpdated, "Go through to the vault.", 4.0);
    saveCheckpoint("Vault door");
}

void vaultThread()
{
    setCurrentObjective("Trap the ghost.");
    displayMessage(eHudMessage_ObjectivesUpdated, "Trap the ghost.", -1.0);
    spawnFoe(sp_vault, "CFloater", "floater\\Lobber_Cultist.cit");
    waitForClear();
    setCurrentObjective("Mission complete.");
    displayMessage(eHudMessage_ObjectivesUpdated, "Mission complete.", 6.0);
}
'''


def make_document():
    doc, sec = R.new_level(STEM, 'A short mission: the hall, the dark room, the vault.',
                           hero=(0.0, 0.5, -34.0),
                           companions={'Winston': (-8, 0.5, -37), 'Egon': (-3, 0.5, -37),
                                       'Peter': (3, 0.5, -37), 'Ray': (8, 0.5, -37)},
                           section_lo=(-24, -20, -44), section_hi=(24, 24, 70))
    doc.nav.props['cell'] = 3.0          # the 8 ft corridors need cells narrower than them
    R.room(sec, 'hall', -15, -40, 15, -15, 14, doors={'n': DOOR})
    R.room(sec, 'corridor1', -4, -15, 4, 0, 10, open_sides=('n', 's'))
    R.room(sec, 'darkroom', -20, 0, 20, 30, 16, doors={'s': DOOR, 'n': DOOR})
    R.room(sec, 'corridor2', -4, 30, 4, 42, 10, open_sides=('n', 's'))
    R.room(sec, 'vault', -15, 42, 15, 66, 18, doors={'s': DOOR})

    R.lamp_fixture(sec, 'hall_fixture', 0.0, 11.0, -28.0, pole=False)
    R.set_light(doc, 'hall_light', 0.0, 11.0, -28.0, radius=26.0)
    R.set_light(doc, 'corridor1_light', 0.0, 8.0, -8.0, radius=12.0)
    R.lamp_fixture(sec, 'dark_fixture', 0.0, 13.5, 15.0, pole=False)
    R.bulb(doc, 'lampDark', 0.0, 13.0, 15.0, (255, 214, 160), on=True)
    R.set_light(doc, 'corridor2_light', 0.0, 8.0, 36.0, radius=10.0, color=(150, 170, 255))
    R.lamp_fixture(sec, 'vault_fixture', 0.0, 15.0, 54.0, pole=False)
    R.set_light(doc, 'vault_light', 0.0, 15.0, 54.0, radius=30.0, color=(140, 170, 255))
    for name, z in (('hall', -28), ('dark', 15), ('vault', 54)):
        R.probe(doc, 'probe_' + name, 0, 6, z)

    R.spawner(doc, 'sp_dark1', -14.0, 24.0, 'CBiped')
    R.spawner(doc, 'sp_dark2', 14.0, 24.0, 'CBiped')
    R.spawner(doc, 'sp_vault', 0.0, 58.0, 'CFloater', y=4.0)
    R.stock(doc, R.FIEND, 2, -10.0, -12.0, -30.0)
    R.stock(doc, R.CULTIST, 1, 6.0, -12.0, -30.0)

    # a timer, a trigger box, then another: the three ways a beat can start
    t = R.trigger(doc, 'start', -12.0, 2.0, -37.0, (1, 1, 1), on_enter=[])
    t.props.update(state={'block': 'timer', 'params': {'seconds': 1.0}},
                   on_state=[{'block': 'set_objective',
                              'params': {'text': 'Find the vault at the far end.', 'short': 'Find the vault'}}])
    R.trigger(doc, 'enter_dark', 0.0, 3.0, 5.0, (8, 6, 4),
              on_enter=R.hero_only([
                  {'block': 'define_checkpoint', 'params': {'name': 'vault', 'text': 'Vault door'}},
                  {'block': 'run_dn', 'params': {'code': 'beginThread(ambushThread, false);'}}]))
    R.trigger(doc, 'enter_vault', 0.0, 3.0, 46.0, (8, 6, 4),
              on_enter=R.hero_only([{'block': 'run_dn', 'params': {'code': 'beginThread(vaultThread, false);'}}]))
    doc.settings['user_dn'] = BEATS
    return doc


if __name__ == '__main__':
    R.main(make_document, __doc__)
