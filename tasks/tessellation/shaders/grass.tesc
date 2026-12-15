#version 450

layout(vertices = 3) out;

layout(location = 0) in vec3 inWorldPosition[];
layout(location = 1) in vec3 inNormal[];
layout(location = 2) in vec3 inColor[];
layout(location = 0) out vec3 outWorldPosition[];
layout(location = 1) out vec3 outNormal[];
layout(location = 2) out vec3 outColor[];

layout(push_constant) uniform GrassParams
{
  mat4 projView;
  vec4 eye;
  vec4 wind;
  vec4 shape;
  vec4 tess;
} params;

void main()
{
  outWorldPosition[gl_InvocationID] = inWorldPosition[gl_InvocationID];
  outNormal[gl_InvocationID] = inNormal[gl_InvocationID];
  outColor[gl_InvocationID] = inColor[gl_InvocationID];
  gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
  if (gl_InvocationID == 0)
  {
    vec3 center = (inWorldPosition[0] + inWorldPosition[1] + inWorldPosition[2]) / 3.0;
    float distanceToCamera = length(center.xz - params.eye.xz);
    float level = mix(
      max(params.tess.x, 1.0),
      1.0,
      smoothstep(params.tess.y, max(params.shape.z, params.tess.y + 1.0), distanceToCamera));
    gl_TessLevelOuter[0] = level;
    gl_TessLevelOuter[1] = level;
    gl_TessLevelOuter[2] = level;
    gl_TessLevelInner[0] = level;
  }
}
