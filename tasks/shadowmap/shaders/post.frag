#version 450

layout(set = 0, binding = 0) uniform sampler2D hdrImage;
layout(set = 0, binding = 1, std430) readonly buffer Exposure
{
  float value;
} exposure;
layout(set = 0, binding = 2) uniform sampler3D colorLut;

layout(push_constant) uniform PostParams
{
  vec4 options;
} params;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;

vec3 toSrgb(vec3 c)
{
  return mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055,
             greaterThan(c, vec3(0.0031308)));
}

vec3 toLinear(vec3 c)
{
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)),
             greaterThan(c, vec3(0.04045)));
}

void main()
{
  vec3 hdr = texture(hdrImage, uv).rgb;
  vec3 ldr = params.options.x > 0.5
    ? hdr * exposure.value * params.options.z / (vec3(1.0) + hdr * exposure.value * params.options.z)
    : clamp(hdr, 0.0, 1.0);
  if (params.options.y > 0.5)
  {
    vec3 srgb = toSrgb(clamp(ldr, 0.0, 1.0));
    vec3 graded = texture(colorLut, (srgb * 31.0 + 0.5) / 32.0).rgb;
    ldr = toLinear(graded);
  }
  outColor = vec4(ldr, 1.0);
}
