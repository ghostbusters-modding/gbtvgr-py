# Level scripts (Dante)

The generator writes the level module from the trigger blocks, then appends
`settings['user_dn']`. Use blocks for one-shot steps. Use `user_dn` for every loop,
wave, watcher or checkpoint logic. The compiler reference is in dante-toolkit
(`docs/dante_lang.md`, `docs/dante_cookbook.md`).

## What the generator emits

- Externs: `Ghostbuster0` always. A companion, spawner, trigger or group only when a
  block names it. `getVector`, `wait`, `isActorGroupDead`, `killGroupMembers`,
  `gTimeSlice` and `gMainView` only when a block needs them.
- `setupLevel()`: `defineCheckpoint` for each `define_checkpoint` block, the level
  description, effect and sound caches.
- `checkpoint_<name>()`: runs the `on_state` program of each `checkpoint_loaded` trigger.
- `main()`: an endless `idle()` loop. A `stateThread` polls `timer`, `actor_group_dead`
  and `players_downed` triggers.
- All ten `CTrigger` handler stubs for each trigger. A missing export fails the load.

## Rules for user_dn

- Never declare again what the header already declares. A duplicate `extern` compiles
  and verifies, and then the engine refuses the script. Read the generated `.dn` after
  each build and look for duplicates.
- Declare each placed actor you use: `extern CSpawn sp_left;`, with the same name and
  class as the node.
- Declare each `global.dante` function you call: `extern "void wait(float)";`.
- A function in `user_dn` can be called from a block (`run_dn`), because it is emitted
  later in the same module.
- `main()` has no hook. Start your level thread from a `timer` state trigger with a short
  delay (see `boiler_room.py`). It runs after `setupLevel` and any checkpoint restore.

## Known generator traps

- **Once latch before the hero filter.** With `once=True`, the handler sets the latch
  before your program runs. A `run_dn` that returns on `actor != Ghostbuster0` still
  uses up the trigger when a companion enters first. Use `once=False` and keep your own
  latch in `user_dn`, or use a watcher thread instead of a box.
- **Blocking programs lose `actor`.** A program with `wait` runs as a thread with no
  arguments, so `run_dn` code there cannot read `actor`.
- No exposure call is emitted. Call `rampHDRValues` from your level thread.

## Idioms

**Spawn into a group:**
```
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
```
A null spawn is not added, so it counts as down. Lift a flyer 4 ft with `warpTo` after
the spawn, or it can start inside the floor.

**Bounded wait for a clear:**
```
void waitClear(float timeout)
{
    wait(1.0);      // a fresh group can read as dead during the spawn-in
    while (!isActorGroupDead(gWave) && timeout > 0.0) {
        timeout = timeout - *gTimeSlice;
        idle();
    }
}
```
Every loop calls `idle()`. The VM stops a thread that runs too long without it.

**Position watcher.** One thread polls the hero and fires each beat once, in order.
A player who runs past a plane still fires the beat.
```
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
```

**Batches and breathers.** Spawn a fight in batches of two to four. Wait until the
group is down to one or none, rest four to six seconds, then send the next batch.
One flat wave of many enemies plays badly.

**Checkpoints.**
- Define in setup (`define_checkpoint` block), save at a beat end with
  `saveCheckpoint("<same text>")`.
- The restore function is a one-frame event call. Set a resume flag, warp the hero and
  each companion to marks past the beat, and return.
- The level thread reads the flag, sets the world as it was (lights on, barriers down),
  and starts at the next beat. It must never re-arm a beat behind the checkpoint.
- To test from a fresh start, the user picks Restart Level. A load uses the last
  checkpoint in the profile.

**Squad seal** (all four companions must be in a room before a door shuts):
- Use a room-sized `CTrigger` and poll `trigger.containsActor(member)` for each
  companion.
- Command each companion with `walkToActor` to its own mark inside the trigger first.
  A follower idles anywhere within about 25 ft of the hero.
- Generate the marks and the trigger box from the same constants.
- Keep a guard of about 30 s that warps only the stragglers to their own marks.

**HUD.**
- `setCurrentObjective(text)` and then
  `displayMessage(eHudMessage_ObjectivesUpdated, text, secs)`. Use -1.0 to keep it.
- `display(text, dur, slot)` has slots 0 to 5 only. A higher slot becomes slot 0.

**Lights.** `lamp.activate(true)` switches a `CLiteBulb`.
`Ghostbuster0.setFlashlightMode(eFlashlightModeNormal)` turns on the pack light.

**Effects and sounds.** Each name must be a shipped key. It must be in the level
Dependencies and cached in setup (`start_effect` and `play_sfx` blocks do both). An
uncached effect asserts on first use.

**Music.** `setMusic("music/...")` starts a bed or a fight loop. `setMusic("")` stops it.
Play one bed per act and hold a fight cue through the whole fight.

**Dialogue.** Lines are `CDialogDatabaseEntry` externs (`Diag_<Speaker>_<LEVEL>_<id>`)
with text in `world\en\<stem>.txt` (`gbtvgr.level.lang`). Space lines along the walk.
Keep about 20 s between incidental lines. Never play a run of lines over a static
camera.

**Native calls the compiler does not know.**
- The symbol database holds the natives that shipped scripts call.
- For any other class method, add a `native "ret Class::method{@Class}(types)";` line.
- The compiler knows no class hierarchy. Cast to the declaring class before the call.
  Then check the binding in the compiled module.

## Offline proof of the script

`gbtvgr.level.vmharness` runs the compiled module in a headless VM against the level's
actor table. Write scenarios for:
- a clean run;
- every spawn returning null;
- a resume at each checkpoint.

Fail a scenario on a timeout or on any warp in the normal path.
