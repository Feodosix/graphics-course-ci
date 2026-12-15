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
layout(location = 0) out vec4 outColor;

const float PI = 3.14159265359;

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

float distributionGGX(vec3 n, vec3 h, float roughness)
{
  float a = roughness * roughness;
  float a2 = a * a;
  float ndh = max(dot(n, h), 0.0);
  float denominator = ndh * ndh * (a2 - 1.0) + 1.0;
  return a2 / max(PI * denominator * denominator, 0.0001);
}

float geometrySmith(vec3 n, vec3 v, vec3 l, float roughness)
{
  float r = roughness + 1.0;
  float k = r * r / 8.0;
  float ndv = max(dot(n, v), 0.0);
  float ndl = max(dot(n, l), 0.0);
  return ndv / max(ndv * (1.0 - k) + k, 0.0001) *
         ndl / max(ndl * (1.0 - k) + k, 0.0001);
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
  vec3 v = normalize(params.eye.xyz - inWorldPos);
  vec3 l = normalize(params.light.xyz);
  vec3 h = normalize(v + l);
  float ndl = max(dot(n, l), 0.0);
  float ndv = max(dot(n, v), 0.0);
  vec3 f0 = vec3(0.04);
  vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
  float d = distributionGGX(n, h, roughness);
  float g = geometrySmith(n, v, l, roughness);
  vec3 specular = d * g * fresnel / max(4.0 * ndv * ndl, 0.0001);
  vec3 diffuse = (1.0 - fresnel) * albedo / PI;
  vec3 radiance = (diffuse + specular) * ndl * params.light.w;
  radiance += albedo * 0.08;
  vec3 mapped = vec3(1.0) - exp(-radiance * params.options.w);
  outColor = vec4(pow(mapped, vec3(1.0 / 2.2)), 1.0);
}
