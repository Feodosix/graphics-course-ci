#version 450

layout(set = 0, binding = 0) uniform sampler2D albedoRoughnessTex;
layout(set = 0, binding = 1) uniform sampler2D normalMetallicTex;
layout(set = 0, binding = 2) uniform sampler2D depthTex;
layout(set = 0, binding = 3) uniform samplerCube skyTex;
layout(set = 0, binding = 4) uniform sampler2D shadowTex;

layout(push_constant) uniform LightingParams
{
  mat4 invProjView;
  vec4 eye;
  vec4 light;
  vec4 options;
  vec4 shadow;
} params;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;

const float PI = 3.14159265359;

float distributionGGX(vec3 n, vec3 h, float roughness)
{
  float a = roughness * roughness;
  float a2 = a * a;
  float ndh = max(dot(n, h), 0.0);
  float d = ndh * ndh * (a2 - 1.0) + 1.0;
  return a2 / max(PI * d * d, 0.0001);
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

float shadowVisibility(vec3 worldPos, vec3 normal, vec3 lightDir)
{
  vec3 up = abs(lightDir.y) > 0.98 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
  vec3 right = normalize(cross(-lightDir, up));
  vec3 lightUp = cross(right, -lightDir);
  vec2 shadowUv = vec2(dot(right, worldPos), -dot(lightUp, worldPos)) / 200.0 + 0.5;
  float lightDepth = (179.0 - dot(lightDir, worldPos)) / 399.0;
  if (any(lessThan(shadowUv, vec2(0.0))) ||
      any(greaterThan(shadowUv, vec2(1.0))) || lightDepth < 0.0 || lightDepth > 1.0)
    return 1.0;

  float bias = params.shadow.x + params.shadow.y * (1.0 - max(dot(normal, lightDir), 0.0));
  vec2 texel = 1.0 / vec2(textureSize(shadowTex, 0));
  float visible = 0.0;
  for (int y = -2; y <= 2; ++y)
    for (int x = -2; x <= 2; ++x)
      visible += lightDepth - bias <=
        texture(shadowTex, shadowUv + vec2(x, y) * texel).r ? 1.0 : 0.0;
  return visible / 25.0;
}

void main()
{
  float depth = texture(depthTex, uv).r;
  vec4 clip = vec4(uv * 2.0 - 1.0, depth >= 0.999999 ? 1.0 : depth, 1.0);
  vec4 world = params.invProjView * clip;
  vec3 worldPos = world.xyz / world.w;
  vec3 viewDir = normalize(worldPos - params.eye.xyz);
  vec3 hdr;

  if (depth >= 0.999999)
  {
    hdr = texture(skyTex, viewDir).rgb;
  }
  else
  {
    vec4 material = texture(albedoRoughnessTex, uv);
    vec4 normalMetallic = texture(normalMetallicTex, uv);
    vec3 n = normalize(normalMetallic.xyz);
    vec3 v = -viewDir;
    vec3 l = normalize(params.light.xyz);
    vec3 h = normalize(v + l);
    float roughness = clamp(material.a, 0.06, 1.0);
    float metallic = clamp(normalMetallic.w, 0.0, 1.0);
    float ndl = max(dot(n, l), 0.0);
    float ndv = max(dot(n, v), 0.0);
    vec3 f0 = mix(vec3(0.04), material.rgb, metallic);
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
    float d = distributionGGX(n, h, roughness);
    float g = geometrySmith(n, v, l, roughness);
    vec3 specular = d * g * fresnel / max(4.0 * ndv * ndl, 0.0001);
    vec3 diffuse = (1.0 - fresnel) * (1.0 - metallic) * material.rgb / PI;
    hdr = (diffuse + specular) * ndl * params.light.w * shadowVisibility(worldPos, n, l);
    hdr += material.rgb * 0.08;
  }

  outColor = vec4(hdr, 1.0);
}
