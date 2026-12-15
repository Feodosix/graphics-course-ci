#version 450

layout(set = 0, binding = 0) uniform sampler2D heightMap;

layout(push_constant) uniform TerrainParams
{
  mat4 projView;
  vec4 eye;
  vec4 light;
  vec4 options;
} params;

layout(location = 0) out vec2 outUv;
layout(location = 1) out vec3 outWorldPos;
layout(location = 2) out float outHeight;

const vec2 corners[6] = vec2[6](
  vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
  vec2(1.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
);

void main()
{
  uint cell = uint(gl_VertexIndex) / 6u;
  uint triangleVertex = uint(gl_VertexIndex) % 6u;
  vec2 uv = (vec2(cell % 256u, cell / 256u) + corners[triangleVertex]) / 256.0;
  float height = textureLod(heightMap, uv, 0.0).r;
  vec3 worldPos = vec3((uv.x - 0.5) * 128.0,
                       max(height - 0.18, 0.0) * params.options.x,
                       (uv.y - 0.5) * 128.0);
  outUv = uv;
  outWorldPos = worldPos;
  outHeight = height;
  gl_Position = params.projView * vec4(worldPos, 1.0);
}
