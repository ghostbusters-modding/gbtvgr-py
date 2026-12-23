---
name: gb-level-generator
description: Write a Python generator that builds a playable level for Ghostbusters The Video Game Remastered (PC) with the gbtvgr-py level library. Use when the user asks for a new GB map, room, arena, encounter or mission, or to change one made by a generator. Covers geometry, lighting, nav, enemies, Dante level scripts, packaging as a gbhook mod, and the offline gates to run before the user plays it.
---

# Ghostbusters level generator

You write one Python file that describes the level as data. The gbtvgr-py library turns
it into the set (`.bst`), the level (`.lvl`), the compiled script (`.dante`) and the
light probes. The user copies the mod folder into the game and plays it.

You cannot see the game. A level that builds can still load to a black screen, draw
fullbright or leave enemies idle. The offline gates in this skill catch most of that.
Run them every time, and tell the user what is still untested.

## Files in this skill

| File | Read it when |
|---|---|
| `reference/api.md` | You write the generator. Document model, nodes, settings, blocks, build call. |
| `reference/scripting.md` | The level needs more than a trigger block can do: waves, beats, checkpoints, seals. |
| `reference/rules.md` | Always, before the first build. Load-fail rules, lighting, nav, design rules. |
| `examples/lvlkit.py` | Helpers: rooms with doorways, blocks, lights, probes, spawners, enemy stock, build CLI. |
| `examples/boiler_room.py` | A full small level: two rooms, a beat on a plane, two enemy batches, a checkpoint. |

Copy `lvlkit.py` next to the new generator and start from `boiler_room.py`. Do not copy
tables from the user's other levels into a new one unless the user asks.

## Setup

- Python 3.10+ with numpy. gbtvgr-py installed (`pip install -e ".[level]"`) or on `PYTHONPATH`.
- The `dante` compiler package (dante-toolkit `src/`) on `PYTHONPATH`.
- The game install, as `GAME_DIR` or `--game`. The build reads shipped materials, actor
  templates and `global.dante` out of the PODs. It never writes to the game.

```sh
export PYTHONPATH=<gbtvgr-py>/src:<dante-toolkit>/src
export GAME_DIR="<...>/Ghostbusters The Video Game Remastered"
python3 my_level.py -o build/out --mod build/MyLevel
```

The mod folder holds `sets/`, `world/`, `art/lightprobe/<stem>/` and `previews/modinfo.ini`.
The user copies it to `<game>/mods/<MyLevel>/` and loads the level by its stem.

## Workflow

1. **Agree the brief.** Get the route, the rooms, the fights and the beats from the user
   in a short list. The user owns pacing and story. Propose, then wait for their call on
   anything that changes the feel of the level.
2. **Plan on paper first.** Write a table of rooms (x0, z0, x1, z1, floor y, height),
   doorways, hero start, squad marks, spawners and beat planes. Units are feet, +Y up.
   Keep doorways at least 8 ft wide and 10 ft high.
3. **Write the generator.** One `make_document()` that returns a `Document`. Keep every
   number that two parts share (a doorway, a beat plane, a mark) in one constant, so the
   geometry, the actors and the script cannot disagree.
4. **Build.** Fix every error. Read every warning.
5. **Run the gates** (below). A failed gate is a defect. Do not hand over with one open.
6. **Read the generated script.** `<out>/world/<stem>.dn` is the source that compiled.
   Check for duplicate `extern` lines and for handlers you expected.
7. **Hand over.** Say what you built, which gates passed (paste the result lines), and
   what is unverified. The user plays it. Ask for `gbhook.log` if it black-screens.

## Gates

Run these on the mod folder after each build:

```sh
python3 -m dante verify world/<stem>.dante
python3 -m gbtvgr.level.wire validate . <stem>
python3 -m gbtvgr.level.playability spawns . <stem>
python3 -m gbtvgr.level.playability route . <stem> X,Y,Z X,Y,Z ...   # hero start, each beat, the exit
python3 -m gbtvgr.level.playability void sets/<stem>.bst
python3 -m gbtvgr.level.lighting check sets/<stem>.bst
```

And in Python:

```python
from gbtvgr.level import wire, checks
L = wire.open_level('.', '<stem>')
assert not checks.check_sections(L)
bad, stats = checks.cross_check_level(L); assert not bad    # externs bind, handlers exported
assert not checks.class_check(L)
```

Also look at the build log: the navmesh line must say `1 island`, and each room must
have nodes. Check that every material ref is 39 characters or less.

## Hard rules

These come from levels that failed in the game. The full list with reasons is in
`reference/rules.md`.

- Place the hero and the four named companions only (`Ghostbuster0`, `Winston`, `Egon`,
  `Peter`, `Ray`). The library does this from `hero_start` and `companions`.
- Use only enemy rows that a shipped level places: the same class, cit, variant, model.
- Every set needs at least one set light and one probe per room. Without a light a room
  is black. Lights show through the vertex bake only.
- Keep all rooms in one section unless you also build portals.
- A trigger fires for companions too. Filter on `Ghostbuster0`, and see the latch bug in
  `reference/scripting.md`.
- Beats key on a position plane, polled by a watcher thread. A box trigger the player
  must step into again lets a running player skip the beat.
- A checkpoint restore must warp the hero and squad. The engine does not move them.
- Every wait loop has a timeout and calls `idle()`.
- Set exposure in the script (`rampHDRValues`). Night levels sit near 1.15, interiors
  near 1.0 to 1.1. Get darkness from lights and fog, never from low exposure.
