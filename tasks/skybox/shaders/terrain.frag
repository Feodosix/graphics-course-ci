#version 450

layout(set = 0, binding = 0) uniform sampler2D heightMap;
layout(set = 0, binding = 1) uniform sampler2DArray albedoTex;
layout(set = 0, binding = 2) uniform sampler2DArray roughnessTex;
layout(set = 0, binding = 3) uniform sampler2DArray detailHeightTex;

layout(push_constant) uniform TerrainParams
{
  mat4 projView;
  vec4 eye;
  vec4 light;
  vec4 options;
} params;

layout(location = 0) in vec2 inUv;
layout(location = 1) in vec3 inWorldPos;
layout(location = 2) in float inHeight;
layout(location = 0) out vec4 outAlbedoRoughness;
layout(location = 1) out vec4 outNormalMetallic;

float elevation(vec2 uv)
{
  return max(texture(heightMap, uv).r - 0.18, 0.0) * params.options.x;
}

vec4 materialWeights(float height)
{
  vec4 w;
  w.x = 1.0 - smoothstep(0.18, 0.27, height);
  w.y = smoothstep(0.18, 0.27, height) *
        (1.0 - smoothstep(0.40, 0.48, height));
  w.z = smoothstep(0.40, 0.48, height) *
        (1.0 - smoothstep(0.52, 0.62, height));
  w.w = smoothstep(0.52, 0.62, height);
  return w / max(dot(w, vec4(1.0)), 0.0001);
}

void main()
{
  vec4 weights = materialWeights(inHeight);
  vec2 materialUv = inUv * params.options.y;
  vec3 albedo = vec3(0.0);
  float roughness = 0.0;
  vec2 detailSlope = vec2(0.0);
  float texel = 1.0 / 512.0;
  for (int layer = 0; layer < 4; ++layer)
  {
    vec3 coord = vec3(materialUv, float(layer));
    albedo += weights[layer] * texture(albedoTex, coord).rgb;
    roughness += weights[layer] * texture(roughnessTex, coord).r;
    float hRight = texture(detailHeightTex,
                           coord + vec3(texel, 0.0, 0.0)).r;
    float hLeft = texture(detailHeightTex,
                          coord - vec3(texel, 0.0, 0.0)).r;
    float hUp = texture(detailHeightTex,
                        coord + vec3(0.0, texel, 0.0)).r;
    float hDown = texture(detailHeightTex,
                          coord - vec3(0.0, texel, 0.0)).r;
    detailSlope += weights[layer] * vec2(hRight - hLeft, hUp - hDown);
  }
  roughness = clamp(roughness, 0.06, 1.0);

  vec2 terrainTexel = 1.0 / vec2(textureSize(heightMap, 0));
  float slopeX = (elevation(inUv + vec2(terrainTexel.x, 0.0)) -
                  elevation(inUv - vec2(terrainTexel.x, 0.0))) /
                 (2.0 * terrainTexel.x * 128.0);
  float slopeZ = (elevation(inUv + vec2(0.0, terrainTexel.y)) -
                  elevation(inUv - vec2(0.0, terrainTexel.y))) /
                 (2.0 * terrainTexel.y * 128.0);
  vec3 n = normalize(vec3(-slopeX - detailSlope.x * params.options.z,
                          1.0,
                          -slopeZ - detailSlope.y * params.options.z));
  outAlbedoRoughness = vec4(albedo, roughness);
  outNormalMetallic = vec4(n, 0.0);
}
