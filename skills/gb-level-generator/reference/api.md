# gbtvgr.level API for generators

The authoring path: build a `scene.Document`, then call `pipeline.build_all`.
All positions are feet, +Y up. Orientation is (yaw, pitch, roll) in degrees.

## Build call

```python
from gbtvgr.level import pipeline
from gbtvgr.level.library import Library

with Library(game_dir).open() as lib:          # falsy when no POD chain is found
    res = pipeline.build_all(doc, lib, pipeline.BuildOptions(out_dir=OUT, install=False, pod=False),
                             log=print)
if not res.ok:
    raise SystemExit('; '.join(res.errors))
# res.files_dir == OUT/files: sets/, world/, art/
```

`BuildOptions` defaults: `bake_vertex=True, ao=True, lightmaps=False, probes=True,
navmesh=True, pod=True, install=False, launch=False`. Keep `lightmaps=False`. Use
`pod=False` and copy `files/` into a mod folder (see `examples/lvlkit.py`).

Stages: preflight, components, script (writes `world/<stem>.dn` and compiles it), bake,
navmesh, set, level, package. `res.warnings` holds the preflight and nav warnings.

`BuildResult`: `ok`, `errors`, `warnings`, `files_dir`, `dante_path`, `nav`, `set_build`,
`level_build`, `seconds`.

## Document

```python
from gbtvgr.level.scene import (Document, SectionNode, MeshNode, LightNode, ProbeNode,
                                ActorNode, TriggerNode)
doc = Document(stem)
doc.settings.update(set_name=stem, level_stem=stem, description='...',
                    hero_start=[x, y, z], hero_yaw=0.0,
                    companions={'Winston': (x, y, z), 'Egon': ..., 'Peter': ..., 'Ray': ...})
```

Node `.pos` is a numpy array. Set it with `node.pos[:] = (x, y, z)`.

| Node | Key props |
|---|---|
| `SectionNode(name)` | `set_bounds(lo, hi)`. Add meshes with `sec.add(mesh_node)`. Add with `doc.add_node(sec, doc.sections)`. |
| `MeshNode(name)` | `.mesh` = `EditMesh`; `props`: `materials` (list of refs, indexed by `mesh.face_mat`), `collide`, `walkable`, `double_sided`, `uv_scale`. |
| `LightNode(name)` | `props`: `color` [r,g,b] 0..255, `radius`, `gain`. Add to `doc.lights`. |
| `ProbeNode(name)` | Actor ambient. One near the middle of each room. Add to `doc.probes`. |
| `ActorNode(name)` | `props`: `cls`, `template` (a shipped actor name), `template_level` (its level), `created`. `.fields` overrides fields of the cloned block. |
| `TriggerNode(name)` | `props`: `size` [x,y,z] (full extent, `pos` is the centre), `once`, `enabled`, `on_enter`, `on_leave`, `state`, `on_state`. |

Other folders: `doc.skybox.props['donor'] = 'cemetery1'` borrows a shipped sky.
`doc.nav.props`: `cell` (6.0), `max_step` (2.0), `agent_height` (8.0), `max_slope_deg` (40).

Settings the library reads: `set_name`, `level_stem`, `description`, `hero_start`,
`hero_yaw`, `companions`, `template_level` (default `cemetery2`), `user_dn`,
`keep_script`, `extra_deps`, `bake` (`ambient`, `tint`, `contrast`), `max_edge`.

## Geometry

- `EditMesh(verts float32 (N,3), faces int32 (M,3), None, face_mat int32 (M,))`.
  `mesh.planar_uvs(feet_per_tile)` gives world-planar UVs.
- Faces are counter-clockwise seen from the side they face. Room walls face in.
  `lvlkit.mesh_from_quads` winds each quad to the normal you give it.
- `geometry_primitives.box(w, h, d)` has its min corner at the origin. Set `node.pos`.
- A mesh with `collide=True` is a nav blocker. A floor needs `walkable` left on.
- Ramps: keep them under 40 degrees. Stairs with steps: keep a separate, invisible
  ramp mesh for the walk surface, or the hero cannot climb.
- `doc.nav.props['cell']` must be smaller than the narrowest passage. Use 3.0 for an
  8 ft doorway, 2.0 for a 4 ft bridge.

`gbtvgr.level.kit` (columns, stairs, railings, catwalks, door frames) and
`gbtvgr.level.dress` (seeded prop clusters) emit through an object with a
`quad(sec, mat, room, pts, n, collide=True, mesh=None)` method. The library ships no
such emitter for a `Document`. Write a small adapter that collects quads into a
`MeshNode` if you need them.

## Materials and models

Refs are `folder\\name` strings for shipped materials, for example
`library\\ts_floorstones`, `library\\lib_tunnelstone`, `hotel\\black_metal`,
`graveyard\\cobblestone`, `timessquare\\street_lightbulb`. List what exists with
`lib.names(...)` or `lib.material_info(ref)`. Pick one material family per level.

## Actors

Actors are clones of shipped blocks, so they keep their full field schema. You give
the class, a shipped actor of that class, and the level that places it.

| Use | cls | template / level |
|---|---|---|
| Spawner (script-driven) | `CSpawn` | `spEmit_FirstWaveScuttlers1` / `cemetery2`, `created=False`, field `enemyClassName` |
| Live light | `CLiteBulb` | `lite_caveLantern1` / `cemetery1`, fields `onRGB`, `isOn`, `lightInfo.*` |
| Marshmallow mini | `CScuttler` | `Scuttler0` / `timessquare1b`, cit `scuttler\\Mini.cit` |
| Grave fiend | `CBiped` | `biped_GraveFiend1` / `cemetery2`, cit `Biped1\\Fiend_Grave.cit` |
| Cultist | `CFloater` | `floater_Cultist5` / `cemetery1`, cit `floater\\Lobber_Cultist.cit` |

Enemy stock: `spawnCharacter` recycles a dormant actor (`created=False`) of the same
class, cit and variant. Place one per enemy that is alive at the same time. Add the
enemy's dependency list to `settings['extra_deps']`. `lvlkit.MINI` and `lvlkit.FIEND`
carry the lists. Find a new enemy row in a shipped `.lvl` or `.sec`, and copy its
Dependencies.

## Trigger blocks

A block program is a list of `{'block': id, 'params': {...}}`. The generator compiles it
into the trigger's handler.

| Kind | Blocks |
|---|---|
| State (`state` key) | `timer(seconds)`, `actor_group_dead(group)`, `actor_dead(actor)`, `players_downed`, `checkpoint_loaded(checkpoint)` |
| Spawn | `spawn_character(spawner, cls, cit, variant, group, victim)`, `kill_group(group)` |
| Actors | `enable_actor`, `disable_actor`, `enable_trigger(trigger, enabled)`, `warp_actor(actor, pos, orient)` |
| Camera | `camera_fixed(camera, target, blend)`, `camera_orbit(target, radius, seconds)`, `camera_normal` |
| HUD | `display_message(text, seconds)`, `set_objective(text, short)` |
| FX and audio | `start_effect(effect, at, pos)`, `play_sfx(name)`, `set_music(cue)`, `wait(seconds)` |
| Checkpoints | `define_checkpoint(name, text)`, `save_checkpoint(name)` |
| Raw | `run_dn(code)`: Dante lines pasted into the handler |

`wait` and `camera_orbit` block, so a program that holds one runs in its own thread.

Anything with a loop goes in `settings['user_dn']` (see `scripting.md`).

## Other gates and tools

| Call | Catches |
|---|---|
| `playability.spawn_check` (`spawns`) | Spawners, pool rows, trigger centres off nav or outside the section |
| `playability.route_check` (`route`) | No walkable path between waypoints |
| `playability.void_openings` (`void`) | Holes in the collision with no doorway |
| `lighting.check_lighting` (`check`) | Sections that draw fullbright or have no probe |
| `checks.cross_check_level` | Script externs that bind to no actor, missing handlers |
| `checks.class_check`, `check_sections` | Unknown actor class, missing `.sec` layer |
| `lang.check_lang_level` | Dialogue ids with no subtitle line |
| `vmharness` | Runs the compiled script headless against the level's actors |
