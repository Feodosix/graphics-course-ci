#version 450

struct GrassInstance
{
  vec4 positionHeight;
  vec4 directionWidthColor;
};
layout(std430, set = 0, binding = 0) readonly buffer Instances
{
  GrassInstance blades[];
} instances;

layout(push_constant) uniform GrassParams
{
  mat4 projView;
  vec4 eye;
  vec4 wind;
  vec4 shape;
  vec4 tess;
} params;

layout(location = 0) out vec3 outNormal;
layout(location = 1) out vec3 outColor;

void main()
{
  GrassInstance blade = instances.blades[gl_InstanceIndex];
  float t = float(gl_VertexIndex / 2) / 4.0;
  float side = (gl_VertexIndex % 2 == 0) ? -1.0 : 1.0;
  vec2 orientation = blade.directionWidthColor.yz;
  vec3 position = blade.positionHeight.xyz;
  position.xz += orientation * side * blade.directionWidthColor.x * (1.0 - 0.7 * t);
  position.y += blade.positionHeight.w * t;
  vec2 windDir = normalize(params.wind.xy + vec2(0.0001, 0.0));
  float phase = dot(blade.positionHeight.xz, vec2(1.7, 2.3));
  float sway = sin(params.shape.w * params.wind.w + phase + t * 1.5);
  position.xz += windDir * sway * params.wind.z * t * t;
  outNormal = normalize(vec3(-orientation.y, 0.25, orientation.x));
  outColor = mix(vec3(0.08, 0.22, 0.035), vec3(0.28, 0.48, 0.09), blade.directionWidthColor.w);
  gl_Position = params.projView * vec4(position, 1.0);
}
