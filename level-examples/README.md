# level-examples

Six generators, increasing in complexity, over `gbtvgr.level`: the scene
document model, the architectural detail kit, and the compile pipeline a real
mod's `.bst`/`.lvl` come out of. Every mod under `../../mods/*/gen/` is built
on this same library.

| | |
|---|---|
| `01_box_room.py <out.bst>` | one Section, one box mesh, straight to a `.bst`; no game needed |
| `02_two_rooms.py <out.bst>` | two rooms, a lamp and a probe in each, a terrain patch; no game needed |
| `03_kit_vocabulary.py <out.bst>` | a stair, a railed platform, a column, from `gbtvgr.level.kit`; no game needed |
| `04_actors_and_triggers.py -o <dir>` | a hero start, a prop, an inert trigger -> `.bst` + `.lvl`, unlit; needs `--game` |
| `05_full_pipeline.py -o <dir> [--pod]` | the one-call `pipeline.build_all`: navmesh, bake, archive; needs `--game` |
| `06_scripted_trigger.py -o <dir>` | a trigger with a real block program, compiled through dante; needs `--game` |

01-03 write straight to a `.bst`, no installed game required, since
`setfile.compile_set` only consults a library when one is passed. 04-06 clone
their hero, prop and trigger blocks off a shipped level, so they take `--game`
(or read `$GAME_DIR`) and also need `dante-toolkit` on the path, since a level
always carries a compiled `world\*.dante`, scripted trigger or not.

Every room in every one of the six carries a `ProbeNode` at its
`SectionNode.center()`. `compile_set` alone (01-04's own script) has nothing
to bake it against and just warns; `pipeline.build_all` (05, 06, and
`build_mods.py` below) bakes it for real when an offscreen renderer is
available, writing `art\lightprobe\<set>\ambient_0.tex` / `env_0.tex`
alongside the `.bst`.

**In-game lighting history, for whoever touches this next.** A room built by
05/06 (or `build_mods.py`, for all six) first reported pitch black. Two
theories were tried and ruled out: (1) that `pack_vertices()` writes one flat
colour into all four of DECL72's `{11,19,20,21}` slots when it should write
four different directional ones -- wrong, `mods/gen_common/geo.py`, proven to
light rooms correctly across the real mods under `mods/`, does the identical
4-way repeat, same `flags`/`f6c`, a near-identical lighting formula, so that
is the working convention, not a defect; (2) `lightmaps=True` -- made a real
level look *worse* in-game (even the proton stream's unrelated dynamic light
dimmed), so that is reverted, and its lightmap tile header carries a 16-byte
hash the code's own comment admits is "unresolved," a shakier foundation than
the vertex path anyway.

The current theory, now applied, is (3): **every shipped level's own script
calls `postProcessFx.setExposure(...)`** (checked across `cemetery1.dn`,
`firehouse.dn`, `hotel1b.dn`, `library1a.dn`, `library2.dn`,
`timessquare1.dn`, `boss_sp_side.dn` -- all of them, values from 0.9 to 2.0),
and `gbtvgr.level.scripts.py`'s generator never emits that call for any
document, ours or anyone else's built through this pipeline. There is no
`Document`/scene hook for it yet, so `build_mods.py`'s `patch_exposure()`
inserts `postProcessFx.setExposure(1.1)` into the generated `setupLevel()`
and recompiles, after `pipeline.build_all` runs, before staging. This is a
real, checked, consistent pattern across every shipped script -- not a
guess about undocumented bytes like (1) and (2) were -- but it is still
untested in-game as of this writing. 04's own `main()` never bakes or scripts
anything at all, by design (see 05 for the one-call version), so it has no
exposure call either way; only its `build_mods.py` output is patched.

```bash
export PYTHONPATH=../src:../../dante-toolkit/src
python3 01_box_room.py /tmp/room.bst
export GAME_DIR="<path to the game install>"
python3 04_actors_and_triggers.py -o /tmp/example4
```

Read them in order: 01-03 are the whole scene model (`Document` ->
`SectionNode` -> `MeshNode`, then `kit`'s element vocabulary on top of it); 04
adds actors and a trigger over a real template level; 05 is the one call that
replaces everything 04 did by hand, plus lighting and a navmesh; 06 wires a
trigger to an actual block program instead of leaving it inert.

## Prebuilt, as loadable mods

`build_mods.py --game <install>` runs all six `make_document()`s through
`pipeline.build_all` and packages each into a `./mods`-shaped folder here --
`0N_Name/previews/modinfo.ini` plus its `sets/`, `world/`, `art/` -- so they
can be copied straight into `../../mods/` (or wherever gbhook's `mods_root`
points) and loaded in-game. The six are already built; re-run the script to
refresh them after editing a `make_document()`. Every one of these tiny
symmetric rooms currently bakes a navmesh split into two-plus equal islands
(a real `navmesh.py` quirk, not one of these examples) -- harmless for
walking around, worth knowing before trusting AI pathing in one.

## Beyond this folder

These six build every wall from primitives. A real mod almost always starts
from a shipped room instead -- see `../../mods/TransplantDemo/gen/make_demo.py`
for grafting a donor section in, and `../../mods/gen_common/README*.md` for
the heavier plan/set/lvl table-driven engine most levels under `mods/`
actually use `kit` and `dress` through.
