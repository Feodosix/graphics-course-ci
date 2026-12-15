#version 450

layout(set = 0, binding = 0) uniform sampler2D heightMap;

layout(push_constant) uniform TerrainParams
{
  mat4 projView;
  vec4 eye;
  vec4 light;
  vec4 options;
} params;

layout(location = 0) out vec3 outNormal;
layout(location = 1) out vec3 outColor;

float hash(vec2 p)
{
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main()
{
  ivec2 cell = ivec2(gl_InstanceIndex % 32, gl_InstanceIndex / 32);
  vec2 seed = vec2(cell);
  vec2 uv = (seed + vec2(hash(seed + 1.0), hash(seed + 2.0))) / 32.0;
  float terrainHeight = textureLod(heightMap, uv, 0.0).r;
  float scale = terrainHeight > 0.28 ? 0.6 + 1.2 * hash(seed + 3.0) : 0.0;
  vec3 center = vec3(
    (uv.x - 0.5) * 128.0,
    max(terrainHeight - 0.18, 0.0) * params.options.x + scale * 0.3,
    (uv.y - 0.5) * 128.0);

  int face = gl_VertexIndex / 3;
  int vertex = gl_VertexIndex % 3;
  int side = face % 4;
  const vec3 ring[4] = vec3[4](
    vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0),
    vec3(-1.0, 0.0, 0.0), vec3(0.0, 0.0, -1.0));
  vec3 a = vec3(0.0, face < 4 ? 0.8 : -0.45, 0.0);
  vec3 b = ring[side];
  vec3 c = ring[(side + 1) % 4];
  vec3 local = vertex == 0 ? a : (vertex == 1 ? b : c);
  vec3 normal = face < 4 ? cross(c - a, b - a) : cross(b - a, c - a);
  outNormal = normalize(normal);
  outColor = mix(vec3(0.25, 0.27, 0.29), vec3(0.46, 0.42, 0.36), hash(seed + 4.0));
  vec3 position = center + local * vec3(scale, scale, scale);
  gl_Position = params.projView * vec4(position, 1.0);
}
