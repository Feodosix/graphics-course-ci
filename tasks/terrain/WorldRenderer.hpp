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

  struct TerrainParams
  {
    glm::mat4 projView{1.0f};
    glm::vec4 eye{0.0f};
    glm::vec4 light{0.0f, 1.0f, 0.0f, 2.0f};
    glm::vec4 options{22.0f, 24.0f, 0.8f, 1.0f};
  };

  struct NoiseParams
  {
    glm::vec4 shape{3.0f, 2.0f, 0.52f, 0.72f};
    glm::vec4 other{6.0f, 1.0f, 0.0f, 0.0f};
  };

  TerrainParams terrainParams;
  NoiseParams noiseParams;
  bool regenerate = true;
  etna::Image mainViewDepth;
  etna::Image heightMap;
  std::array<etna::Image, 3> materialTextures;
  etna::Sampler heightSampler;
  etna::Sampler materialSampler;
  etna::GraphicsPipeline terrainPipeline;
  etna::ComputePipeline heightPipeline;
  glm::uvec2 resolution{0, 0};
};
