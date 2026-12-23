# Rules that came from failed levels

## The level does not load (black screen, back to the title)

The reason appears only as `PREPARE-ERR` lines in `gbhook.log`. The game replaces that
file on each launch. Ask the user for it before they launch again.

- **Heroes.** Place `Ghostbuster0` and the named companions only. A `Ghostbuster1..3`
  slot is a second, invulnerable companion, and a script that polls it never finishes.
- **Enemy rows.** Use only (class, cit, variant, model, hit points) rows that a shipped
  level places. Search both `world\*.lvl` and `world\*.sec`. Some rows are only in `.sec`.
- **Golem monsters.** `CBipedLarge` grave monsters and other `biped3\Monster_*` or
  `golem_*` cits need `CGolemPartBase` part actors in the level and their physics
  dependency. The error names the monster, not the missing part. Avoid them unless you
  copy the full set from the shipped level that places them.
- **Thin collision boxes.** A solid prop with any collision box thinner than 0.15 ft is
  refused, and the load fails. Measure the model before you make it solid.
- **Collision budget.** Keep the total collision meshes of solid props under about 1200.
  Preflight also refuses one solid prop with more than 20 collision parts.
- **Material refs.** Keep each `folder\name` ref at 39 characters or less. 41 or more
  crashes the load. Exactly 40 draws untextured.
- **Handlers.** Every `CTrigger` needs all ten handler exports. The generator writes
  them for trigger nodes. A hand-written handler must use the parameter types the `.lvl`
  gives (`@CCharacter`, not `@CGhostbuster`).
- **Effects.** Keep the effect union (level effects plus every pooled enemy's effects)
  well under 256. Aim for under 180.
- **Duplicate externs.** The compiler and the verifier accept them. The engine refuses
  the script.
- **Escaped paths.** Path-valued fields take `\\` in the level text. `wire validate`
  finds a mistake.

## Geometry and collision

- Keep every room in one section. A set with a one-leaf BSP only ever consults section 0,
  so a second section's collision is never used.
- A (section, material) mesh bucket must stay under 65535 vertices.
- No two coplanar faces in the same place. They flicker.
- A 45 degree collision ramp is too steep for the hero. Keep stair treads as collision
  and shape the walk with an invisible ramp under 40 degrees.
- Seal the world. Every gap the camera can see shows the void. Run the `void` gate, and
  give outdoor levels a backdrop ring and a lid as geometry.
- Large outdoor surfaces need coarse tessellation, or the bake runs for hours.

## Nav

- The build log must say `1 island`. Two islands means a doorway or ramp did not link.
- The nav cell must be smaller than the narrowest passage.
- A climb of 2 ft or more per cell is a cliff. The link is refused.
- A spawner over a blocked cell leaves the enemy idle. Place spawners on open floor,
  away from walls and doorways. The `spawns` gate checks this.
- Companions snap to nav. A mark off the nav moves.

## Lighting

- A set light (`LightNode`) never lights walls live. Only the baked vertex colour shows.
  The pipeline cuts meshes to `max_edge` (4 ft) before the bake, so keep that on.
- A room with no set light is black whatever else you do.
- A light the script switches must be a `CLiteBulb` actor.
- Actors take light from the nearest probe only. Put one probe in each room.
- Keep baked wall brightness in the middle band. Near-white reads as fullbright.
- Exposure: shipped night levels use 1.15 to 1.225, interiors 1.0 to 1.1, the darkest
  0.9. A level at 0.3 was too dark to play. Contrast 1.1 to 1.3.
- For depth outdoors, use fog colour and distance, not black fog.

## Orientation and models

- The game draws left-handed. Geometry imported from a right-handed tool must be
  mirrored in x, or text and textures read backwards.
- Animated models (doors, gates, cars) draw pose 0 until the script calls `setFrame`.
  Their raw parts can sit 90 degrees off. Measure the posed model, not the raw parts. A
  door that must stand shut needs `setFrame(1.0)` in setup.
- A trigger `size` is the full extent and `pos` is the centre. Put the centre at floor
  height plus half the box height, or the hero walks under it.

## Design rules from playtests

- **One look.** One material family per level. Do not mix rooms from several shipped
  levels. The player sees the joins at once.
- **Set pieces sparingly.** A large shipped piece used whole reads well. Many small
  borrowed pieces read as a collage.
- **Pacing.** The player can outrun scripted events. Make the route longer, add
  stairs and turns, or use a door the squad opens after a line. Key beats to planes.
- **Dialogue on the move.** Spread lines along the walk.
- **Fights in batches** with short rests. Give each fight a clear start and end cue.
- **The user decides.** Story, pacing and the space are the user's. Draft, show,
  then wait for their notes.
