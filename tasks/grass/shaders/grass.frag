#version 450

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec3 inColor;

layout(location = 0) out vec4 outAlbedoRoughness;
layout(location = 1) out vec4 outNormalMetallic;

void main()
{
  vec3 normal = gl_FrontFacing ? inNormal : -inNormal;
  outAlbedoRoughness = vec4(inColor, 0.82);
  outNormalMetallic = vec4(normalize(normal), 0.0);
}
