# Color grading reference

The source is `resources/textures/test_tex_1.png`, already included in this repository.
`reference_graded.png` is a warmer variant of that image: red is multiplied by
1.04 and raised by 0.025, green is multiplied by 0.98 and raised by 0.008,
and blue is reduced slightly in bright areas and raised in shadows. Values are
clamped to the 0–1 range before conversion to 8-bit RGB.

`build_lut.py` compares the aligned source and graded images, averages the
graded pixels in each 32×32×32 source-color cell, and fills empty cells from
their nearest populated cell. The resulting `lut.rgba` is uploaded as an
`R8G8B8A8_UNORM` 3D texture with trilinear filtering.

To regenerate the LUT:

```sh
python tasks/tonemapping/build_lut.py resources/textures/test_tex_1.png \
  tasks/tonemapping/reference_graded.png tasks/tonemapping/lut.rgba
```

The renderer lets you toggle tone mapping, color grading, and shared-memory
histogram accumulation independently in ImGui.
