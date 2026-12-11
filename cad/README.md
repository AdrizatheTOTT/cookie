# NOSE-BOT CAD

All files are in millimetres. Overall assembly size: 100 x 100 x 146.2 mm.

## Parts (`parts/`)

| File | Part | Bounding box X x Y x Z (mm) |
|---|---|---|
| `P01_Base.stl` | Base | 100 x 100 x 42 |
| `P02_Lid.stl` | Lid | 100 x 100 x 9 |
| `P03_Yoke.stl` | Neck yoke | 88 x 88 x 34 |
| `P04_Head.stl` | Head shell | 70 x 85 x 60 |
| `P05_Back_cover.stl` | Head back cover | 70 x 5 x 60 |
| `P06_Sensor_chamber.stl` | Gas sensor chamber | 48 x 35.7 x 19.5 |
| `P07_Bellows_pushrod.stl` | Sniffing bellows with pushrod | 26.8 x 39.9 x 26.8 |

Each part file is in the coordinate frame it was modelled in, not in its
assembled position. Use the assembly files to see how the parts fit together.

## Assembly (`assembly/`)

| File | Use |
|---|---|
| `NOSEBOT_Assembly.stl` | All parts in position, single mesh |
| `NOSEBOT_Assembly.3mf` | Same, for slicers and CAD viewers |
| `NOSEBOT_Assembly.glb` | Same, for web and 3D viewers |
| `NOSEBOT_Assembly_preview.png` | Rendered preview |

The assembly sits with the base centred on the origin: X and Y from -50 to +50,
Z from -21 to +125.2.

## Notes

- The STL files are high-resolution exports (roughly 150,000 to 500,000
  triangles per part), so they are large. Reduce the mesh before using them in
  a physics simulator.
- These are exported meshes. The editable nTop source files are not included.
