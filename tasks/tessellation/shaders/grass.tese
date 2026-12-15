#version 450

layout(triangles, equal_spacing, ccw) in;

layout(location = 0) in vec3 inWorldPosition[];
layout(location = 1) in vec3 inNormal[];
layout(location = 2) in vec3 inColor[];
layout(location = 0) out vec3 outNormal;
layout(location = 1) out vec3 outColor;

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
  vec3 position = gl_TessCoord.x * inWorldPosition[0] +
    gl_TessCoord.y * inWorldPosition[1] + gl_TessCoord.z * inWorldPosition[2];
  float t = gl_TessCoord.z;
  vec2 windDir = normalize(params.wind.xy + vec2(0.0001, 0.0));
  float phase = dot(inWorldPosition[2].xz, vec2(1.7, 2.3));
  float sway = sin(params.shape.w * params.wind.w + phase + t * 1.5);
  position.xz += windDir * sway * params.wind.z * t * t;
  outNormal = normalize(gl_TessCoord.x * inNormal[0] +
    gl_TessCoord.y * inNormal[1] + gl_TessCoord.z * inNormal[2]);
  outColor = gl_TessCoord.x * inColor[0] +
    gl_TessCoord.y * inColor[1] + gl_TessCoord.z * inColor[2];
  gl_Position = params.projView * vec4(position, 1.0);
}
