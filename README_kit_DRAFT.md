# Architectural detail kit (DRAFT, not yet passed over by the user)

This is a draft for the level authoring README. Every section is new and
needs the user's tailoring pass before it goes anywhere public.

## What it is

`gbtvgr.level.kit` turns a box room into a place: trusses, columns, beams,
ducts, pipes, railings, stairs, mezzanines, door frames, cornices, containers.
`gbtvgr.level.dress` places the props around them: crate islands, pallet
stacks, barrel rows, cordons. Neither knows about a level. The kit emits quads
through whatever emitter the generator already has, and the dressing returns
prop rows the generator writes however it writes props.

## The emitter protocol

An emitter is any object with

    g.quad(sec, mat, room, pts, n, collide=True, mesh=None)

`pts` are four points in order, `n` is the explicit unit normal, `mat` is the
level's material key, `mesh` the mesh name to bucket into. Solids face out;
room walls face in. An emitter may also carry

    g.collide_quad(pts)

in which case every kit face collides as one untessellated quad however
finely it is drawn. Without it, each drawn quad collides on its own.

Tessellation is read from the emitter (`g.tess`, or `g.mod.TESS` for a
`gen_common.geo.Geo`) and defaults to 2 ft. Every element takes `tess`: `None`
for the emitter's step, a number to override, `0` for one quad per face. Long
members should keep the engine step because the vertex bake is per vertex;
posts, rungs, brackets and ribs are emitted untessellated already.

Keep a (section, material, mesh) bucket under 16k quads: the index buffer is
16-bit. Four 72 ft trusses are about 2.4k quads.

A face buried in a wall or in another member is never drawn: `box` takes
`skip`, `truss` takes `caps`, `railing` takes `wall_ends`, `purlins` take
`over` (the chord spans they cross). Two coplanar faces z-fight in the game,
and the demo's scan (`mods/.build/kit/scan_demo.py`) is the check.

## Elements

Every element takes `(g, sec, room, ...)`, material keys as strings, and
returns the solid boxes it made as `(x0, y0, z0, x1, y1, z1)` so the caller
can cut nav exclusions. All axis-aligned, feet, +Y up.

| element | what it makes |
|---|---|
| `box` | six outward faces; `top`, `bottom`, `skip` drop faces on a floor, a ceiling, a wall |
| `column` | a shaft with a base band and a cap band in a second material, proud of the shaft, nothing coplanar |
| `beam` | a horizontal member along x or z |
| `truss` | open web: two chords, verticals on the bay lines, Warren diagonals; overhead, no collision |
| `purlins` | a row of small beams across the trusses at a pitch |
| `duct` | a rectangular run along an axis-aligned polyline, a cube joint at every elbow |
| `pipe` | an octagonal run with flats top and bottom, hangers to a ceiling or brackets to a wall |
| `railing` | posts and rails along a line; posts collide, the rails collide as one thin invisible box |
| `stair` | real treads and risers, a sloped soffit, stringers both sides; treads collide; returns `(boxes, slope)` |
| `platform` | a raised deck: walkable top, soffit, fascia, a grid of posts |
| `ladder` | two stiles and rungs against a face |
| `catwalk` | a platform railed both long sides with a stair or a ladder at one end; returns `(boxes, slope)` |
| `door_frame` | jambs and a lintel proud of the wall round an aperture |
| `window_bay` | a recess into the wall: four reveals facing in and a back pane in a glass material; returns nothing solid |
| `cornice`, `dado` | a band proud of the wall along a side; the dado collides |
| `pilasters` | columns against a wall at a pitch |
| `container` | a shipping container, corrugated by alternating flat strips and proud rib boxes; under 200 quads at 40 ft |
| `gantry` | two legs and a bridge beam |
| `skylight_monitor` | a raised roof box over a ceiling hole with a clerestory glass band; faces in |
| `bollard`, `kerb_run` | an octagonal post; a low box |
| `nav_exclusions` | solid boxes to grid rects, merged, a cell taken only where a box overlaps it by more than `slack` (1 ft) both ways |

The caller cuts the hole for a `door_frame`, a `window_bay` and a
`skylight_monitor`; the kit only adds what stands in or around it.

### The stair and the nav

The nav engine links two 6 ft cells only under 2 ft of climb, so a flight is
walkable for the nav only while `run > 3 x rise`. `stair` asserts that unless
`check_nav=False`. Feed the returned slope quad to the nav as a ramp zone; the
treads are what the player stands on and a stepped collision reads as steps.
For clean links the flight should start and end on cell lines.

### Nav exclusions

`nav_exclusions(boxes, cell=6.0, slack=1.0, origin=(0, 0), floor_y=None, head=6.5)`
snaps every box to the grid and merges neighbours. A 2 ft post on a cell
corner takes no cell (the shipped generators rely on that); a banded column
does, because the band pushes the overlap past `slack`. Pass `floor_y` to
drop overhead boxes (trusses, ducts) and boxes under the floor.

## Prop clusters

`gbtvgr.level.dress` returns lists of rows

    dict(model=..., pos=(x, y, z), yaw=deg, solid=bool, aabb=(x0, y0, z0, x1, y1, z1))

Every cluster is seeded and deterministic, keeps a 3 ft lane clear at its
footprint edge and never overlaps its own rows. `dress.overlaps(rows)` checks
any set of rows, `dress.nav_boxes(rows)` hands the solid ones to
`kit.nav_exclusions`.

| cluster | default models |
|---|---|
| `crate_island(anchor, (w, d), ...)` | museum and industrial crates, small ones stacked on big ones |
| `pallet_stack(anchor, n)` | `industrial\pallet_wood` |
| `barrel_row(anchor, axis, count)` | `lost_island\stbarrel1/2`, `industrial\explosivebarrel` |
| `cable_spools(anchor, (w, d), count)` | `lost_island\scranegear` on its rim (no drum ships) |
| `net_pile(anchor, count)` | `lost_island\junk*` and a lifesaver (no net ships) |
| `sawhorse_cordon(line, pitch)` | `street\cautionsawhorse01` with `street\cone01` between |
| `lamp_post_row(line, pitch, height)` | `museum\swinglight` hung at `height` (no post ships) |
| `bollard_row(line, pitch)` | `street\cautionbarrel01` (use `kit.bollard` for geometry ones) |
| `tyre_fenders(line, pitch, drop)` | `ecto1\ecto1b_tire` hung off the quay face |

Footprints come from `dress.KNOWN`, main-box bounds measured off the shipped
.smb files. For any other model pass `sizes=dress.measure(models, smb_dir)`.

## Verified so far

- `tests/test_level_kit.py` and `tests/test_level_dress.py` run without a
  corpus.
- `mods/.build/kit/demo_set.py` builds one 72 x 60 x 30 ft shed through
  `gen_common.geo` (material masks, nav selftest, both collision selftests)
  and `render_demo.py` shoots it with the editor's renderer. Nothing has been
  seen in the game yet.
