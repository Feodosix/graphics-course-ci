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

layout(location = 0) out vec3 outWorldPosition;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec3 outColor;

void main()
{
  GrassInstance blade = instances.blades[gl_InstanceIndex];
  float t = gl_VertexIndex == 2 ? 1.0 : 0.0;
  float side = gl_VertexIndex == 0 ? -1.0 : (gl_VertexIndex == 1 ? 1.0 : 0.0);
  vec2 orientation = blade.directionWidthColor.yz;
  vec3 position = blade.positionHeight.xyz;
  position.xz += orientation * side * blade.directionWidthColor.x * (1.0 - 0.7 * t);
  position.y += blade.positionHeight.w * t;
  outWorldPosition = position;
  outNormal = normalize(vec3(-orientation.y, 0.25, orientation.x));
  outColor = mix(vec3(0.08, 0.22, 0.035), vec3(0.28, 0.48, 0.09), blade.directionWidthColor.w);
  gl_Position = vec4(position, 1.0);
}
