#pragma once

#include <array>
#include <etna/Image.hpp>
#include <etna/Sampler.hpp>
#include <etna/Buffer.hpp>
#include <etna/GraphicsPipeline.hpp>
#include <etna/ComputePipeline.hpp>
#include <glm/glm.hpp>
#include "FramePacket.hpp"

class WorldRenderer
{
public:
  void allocateResources(glm::uvec2 swapchain_resolution);
  void allocateDepth(glm::uvec2 swapchain_resolution);
  void loadShaders();
  void setupPipelines(vk::Format swapchain_format);
  void update(const FramePacket& packet);
  void drawGui();
  void renderWorld(
    vk::CommandBuffer cmd_buf, vk::Image target_image, vk::ImageView target_image_view);

private:
  void uploadMaterialTextures();
  void uploadColorLut();

  struct TerrainParams
  {
    glm::mat4 projView{1.0f};
    glm::vec4 eye{0.0f};
    glm::vec4 light{0.0f, 1.0f, 0.0f, 2.0f};
    glm::vec4 options{22.0f, 24.0f, 0.8f, 1.0f};
  };

  struct LightingParams
  {
    glm::mat4 invProjView{1.0f};
    glm::vec4 eye{0.0f};
    glm::vec4 light{0.0f, 1.0f, 0.0f, 2.0f};
    glm::vec4 options{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec4 shadow{0.002f, 0.01f, 0.0f, 0.0f};
  };

  struct SkyParams
  {
    glm::vec4 sun{0.35f, 0.8f, 0.25f, 4.0f};
    glm::vec4 horizon{0.45f, 0.68f, 0.95f, 0.0f};
    glm::vec4 zenith{0.015f, 0.07f, 0.24f, 0.0f};
    glm::vec4 cloud{0.52f, 0.012f, 850.0f, 3.0f};
    glm::vec4 layer{120.0f, 280.0f, 12.0f, 2.0f};
    glm::vec4 extra{6500.0f, 1.0f, 0.0f, 0.0f};
  };

  struct NoiseParams
  {
    glm::vec4 shape{3.0f, 2.0f, 0.52f, 0.72f};
    glm::vec4 other{6.0f, 1.0f, 0.0f, 0.0f};
  };

  struct ExposureParams
  {
    glm::vec4 timing{1.0f / 60.0f, 0.18f, 0.0f, 0.0f};
  };

  struct PostParams
  {
    glm::vec4 options{1.0f, 1.0f, 1.0f, 0.0f};
  };

  struct GrassParams
  {
    glm::mat4 projView{1.0f};
    glm::vec4 eye{0.0f};
    glm::vec4 wind{1.0f, 0.0f, 0.2f, 2.0f};
    glm::vec4 shape{0.75f, 1.3f, 70.0f, 0.0f};
    glm::vec4 tess{8.0f, 15.0f, 1.0f, 0.0f};
  };

  TerrainParams terrainParams;
  LightingParams lightingParams;
  glm::mat4 shadowProjView{1.0f};
  SkyParams skyParams;
  NoiseParams noiseParams;
  ExposureParams exposureParams;
  PostParams postParams;
  GrassParams grassParams;
  bool regenerate = true;
  bool rebakeSky = true;
  bool sharedHistogram = true;
  bool initializeExposure = true;
  float shadowBias = 0.0005f;
  float shadowSlopeBias = 0.002f;
  float lastFrameTime = 0.0f;
  etna::Image mainViewDepth;
  etna::Image shadowMap;
  etna::Image hdrImage;
  etna::Image colorLut;
  etna::Image gbufferAlbedo;
  etna::Image gbufferNormal;
  etna::Image heightMap;
  etna::Image skyCube;
  etna::Image cloudCube;
  std::array<etna::Image, 3> materialTextures;
  etna::Sampler heightSampler;
  etna::Sampler materialSampler;
  etna::Sampler screenSampler;
  etna::Sampler shadowSampler;
  etna::Sampler skySampler;
  etna::Sampler lutSampler;
  etna::Buffer extremaBuffer;
  etna::Buffer histogramBuffer;
  etna::Buffer exposureBuffer;
  etna::Buffer grassInstances;
  etna::Buffer grassIndirect;
  etna::Buffer grassIndices;
  etna::GraphicsPipeline depthPipeline;
  etna::GraphicsPipeline shadowPipeline;
  etna::GraphicsPipeline rockDepthPipeline;
  etna::GraphicsPipeline rockSurfacePipeline;
  etna::GraphicsPipeline grassSurfacePipeline;
  etna::GraphicsPipeline grassFixedPipeline;
  etna::GraphicsPipeline terrainPipeline;
  etna::GraphicsPipeline lightingPipeline;
  etna::GraphicsPipeline postPipeline;
  etna::ComputePipeline heightPipeline;
  etna::ComputePipeline skyPipeline;
  etna::ComputePipeline cloudPipeline;
  etna::ComputePipeline extremaPipeline;
  etna::ComputePipeline histogramPipeline;
  etna::ComputePipeline sharedHistogramPipeline;
  etna::ComputePipeline exposurePipeline;
  etna::ComputePipeline grassGeneratePipeline;
  glm::uvec2 resolution{0, 0};
};
