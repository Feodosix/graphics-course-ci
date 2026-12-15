# Terrain material textures

`materials.rgba` contains 512×512 RGBA images for the terrain materials. Images are packed by channel (albedo, roughness, height), then by material (sand, grass, rock, snow). Mip levels are generated when the application starts.

The source textures are from Poly Haven under its CC0 license:

| Material | Source |
| --- | --- |
| Sand | https://polyhaven.com/a/sand_03 |
| Grass | https://polyhaven.com/a/sparse_grass |
| Rock | https://polyhaven.com/a/rock_06 |
| Snow | https://polyhaven.com/a/snow_01 |

Each material uses the 1K JPEG Diffuse, Rough and Displacement maps, resized to 512×512.
