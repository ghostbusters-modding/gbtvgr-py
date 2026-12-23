DRAFT. Sections for README.md, for the author's pass. Each block names the
README section it extends; nothing here is in README.md yet.

## Use it  (append after the `# levels and characters` block)

```bash
# whole levels: the .lvl, every .sec layer it names, the .bst, script, lang
gbtvgr level info "<game>" hotel1a              # counts per file, set tables
gbtvgr level roundtrip-test "<game>"            # 364/364 files byte-identical
gbtvgr level validate out/corpus hotel1a --sets out/sets

# a baked room from one set standing inside another
gbtvgr transplant check-refs sets/abyss.bst
gbtvgr transplant append sets/abyss.bst sets/cemetery1.bst 42 \
        --offset -400 30 150 -o out/abyss_plus.bst --stage out/mod
gbtvgr transplant check-additive sets/abyss.bst out/abyss_plus.bst
```

```python
from gbtvgr.level import wire, transplant, checks

lv = wire.open_level("<game>", "library1b")     # or a dir holding world/ and sets/
sum(1 for _ in wire.actors(lv))                 # .lvl plus its layers: 369 + ...
wire.write_level(lv, "out")                     # byte-identical to what it read
```

## What is verified  (three rows for the table)

| whole level open and write, every shipped level, 127 files from a directory and 364 through the POD chain | `--lvl-corpus` `--bst-corpus`, `--game` |
| `transplant.check_refs` empty on every shipped set; the cemetery1 to abyss graft replays to its md5, a second pair and a double append pass verify, geom check and additivity | `--bst-corpus` |
| the editor's authoring layer: set compile, level compile with .sec layers, nav, bake, BSP, scripts, pipeline and package, ported with their tests | `--game`, numpy |

## Layout  (a new block under `sets/`)

```
    level/            one level as the engine reads it, and the tools that make one
        wire.py       Level: .lvl + .sec layers + .bst + script + lang, byte round trip
        library.py    the mounted archives as one index
        transplant.py move a baked section between sets, additively
        checks.py     script <-> level <-> set cross-checks, class and section checks
        lang.py       subtitle tables
        vmharness.py  the Dante VM driven by a Level's own actor table
        placement.py  .smb bounds and placement invariants
        scene.py ... bake.py, navmesh.py, scripts.py, pipeline.py, package.py
                      the authoring layer, ported from gbtvgr-editor (numpy)
```

`level.wire` builds on `lvl` and `sets`; the authoring modules build on all
of it and need `pip install -e ".[level]"` for numpy. The wire layer and every
codec stay dependency-free.
