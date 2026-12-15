#include "WorldRenderer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include <etna/Etna.hpp>
#include <etna/GlobalContext.hpp>
#include <etna/OneShotCmdMgr.hpp>
#include <etna/PipelineManager.hpp>
#include <etna/RenderTargetStates.hpp>
#include <glm/ext.hpp>
#include <imgui.h>

namespace
{
constexpr uint32_t kHeightSize = 1024;
constexpr uint32_t kMaterialSize = 512;
constexpr uint32_t kMipLevels = 10;
constexpr uint32_t kMaterialCount = 4;
} // namespace

void WorldRenderer::allocateDepth(glm::uvec2 swapchain_resolution)
{
  resolution = swapchain_resolution;
  mainViewDepth = etna::get_context().createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{resolution.x, resolution.y, 1},
    .name = "terrain_depth",
    .format = vk::Format::eD32Sfloat,
    .imageUsage = vk::ImageUsageFlagBits::eDepthStencilAttachment,
  });
}

void WorldRenderer::allocateResources(glm::uvec2 swapchain_resolution)
{
  allocateDepth(swapchain_resolution);
  auto& ctx = etna::get_context();
  heightMap = ctx.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{kHeightSize, kHeightSize, 1},
    .name = "terrain_height_R32_SFLOAT",
    .format = vk::Format::eR32Sfloat,
    .imageUsage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
  });
  for (std::size_t i = 0; i < materialTextures.size(); ++i)
  {
    const char* names[] = {"material_albedo", "material_roughness", "material_height"};
    materialTextures[i] = ctx.createImage(etna::Image::CreateInfo{
      .extent = vk::Extent3D{kMaterialSize, kMaterialSize, 1},
      .name = names[i],
      .format = i == 0 ? vk::Format::eR8G8B8A8Srgb : vk::Format::eR8G8B8A8Unorm,
      .imageUsage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
      .layers = kMaterialCount,
      .mipLevels = kMipLevels,
    });
  }
  heightSampler = etna::Sampler(etna::Sampler::CreateInfo{
    .filter = vk::Filter::eLinear,
    .addressMode = vk::SamplerAddressMode::eClampToEdge,
    .name = "height_sampler",
  });
  materialSampler = etna::Sampler(etna::Sampler::CreateInfo{
    .filter = vk::Filter::eLinear,
    .addressMode = vk::SamplerAddressMode::eRepeat,
    .mipmapMode = vk::SamplerMipmapMode::eLinear,
    .name = "material_sampler",
  });
  uploadMaterialTextures();
}

void WorldRenderer::uploadMaterialTextures()
{
  constexpr std::size_t layerBytes = kMaterialSize * kMaterialSize * 4;
  std::vector<std::uint8_t> materialData(layerBytes * kMaterialCount * materialTextures.size());
  std::ifstream file(
    GRAPHICS_COURSE_ROOT "/tasks/terrain/textures/materials.rgba", std::ios::binary);
  if (!file.read(
        reinterpret_cast<char*>(materialData.data()),
        static_cast<std::streamsize>(materialData.size())))
    throw std::runtime_error("Terrain material textures are missing or incomplete");

  auto& ctx = etna::get_context();
  auto oneShot = ctx.createOneShotCmdMgr();
  for (uint32_t channel = 0; channel < materialTextures.size(); ++channel)
  {
    std::vector<std::uint8_t> bytes;
    std::vector<vk::BufferImageCopy2> copies;
    for (uint32_t layer = 0; layer < kMaterialCount; ++layer)
    {
      uint32_t dim = kMaterialSize;
      std::vector<std::uint8_t> pixels(dim * dim * 4);
      const std::size_t offset = (channel * kMaterialCount + layer) * layerBytes;
      std::copy_n(materialData.data() + offset, layerBytes, pixels.data());

      for (uint32_t mip = 0; mip < kMipLevels; ++mip)
      {
        copies.push_back(vk::BufferImageCopy2{
          .bufferOffset = bytes.size(),
          .bufferRowLength = 0,
          .bufferImageHeight = 0,
          .imageSubresource =
            vk::ImageSubresourceLayers{
              .aspectMask = vk::ImageAspectFlagBits::eColor,
              .mipLevel = mip,
              .baseArrayLayer = layer,
              .layerCount = 1,
            },
          .imageOffset = vk::Offset3D{0, 0, 0},
          .imageExtent = vk::Extent3D{dim, dim, 1},
        });
        bytes.insert(bytes.end(), pixels.begin(), pixels.end());
        if (dim == 1)
          break;
        const uint32_t nextDim = dim / 2;
        std::vector<std::uint8_t> smaller(nextDim * nextDim * 4);
        for (uint32_t y = 0; y < nextDim; ++y)
        {
          for (uint32_t x = 0; x < nextDim; ++x)
          {
            for (uint32_t component = 0; component < 4; ++component)
            {
              uint32_t sum = 0;
              for (uint32_t dy = 0; dy < 2; ++dy)
                for (uint32_t dx = 0; dx < 2; ++dx)
                  sum += pixels[4 * ((2 * y + dy) * dim + (2 * x + dx)) + component];
              smaller[4 * (y * nextDim + x) + component] = static_cast<std::uint8_t>(sum / 4);
            }
          }
        }
        pixels.swap(smaller);
        dim = nextDim;
      }
    }

    auto staging = ctx.createBuffer(etna::Buffer::CreateInfo{
      .size = bytes.size(),
      .bufferUsage = vk::BufferUsageFlagBits::eTransferSrc,
      .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
      .allocationCreate =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
      .name = "terrain_material_staging",
    });
    std::memcpy(staging.data(), bytes.data(), bytes.size());
    auto cmd = oneShot->start();
    ETNA_CHECK_VK_RESULT(cmd.begin(vk::CommandBufferBeginInfo{}));
    etna::set_state(
      cmd,
      materialTextures[channel].get(),
      vk::PipelineStageFlagBits2::eTransfer,
      vk::AccessFlagBits2::eTransferWrite,
      vk::ImageLayout::eTransferDstOptimal,
      vk::ImageAspectFlagBits::eColor);
    etna::flush_barriers(cmd);
    cmd.copyBufferToImage2(vk::CopyBufferToImageInfo2{
      .srcBuffer = staging.get(),
      .dstImage = materialTextures[channel].get(),
      .dstImageLayout = vk::ImageLayout::eTransferDstOptimal,
      .regionCount = static_cast<uint32_t>(copies.size()),
      .pRegions = copies.data(),
    });
    etna::set_state(
      cmd,
      materialTextures[channel].get(),
      vk::PipelineStageFlagBits2::eFragmentShader,
      vk::AccessFlagBits2::eShaderSampledRead,
      vk::ImageLayout::eShaderReadOnlyOptimal,
      vk::ImageAspectFlagBits::eColor);
    etna::flush_barriers(cmd);
    ETNA_CHECK_VK_RESULT(cmd.end());
    oneShot->submitAndWait(std::move(cmd));
  }
}

void WorldRenderer::loadShaders()
{
  etna::create_program("terrain_height", {TERRAIN_SHADERS_ROOT "heightmap.comp.spv"});
  etna::create_program(
    "terrain_surface",
    {
      TERRAIN_SHADERS_ROOT "terrain.vert.spv",
      TERRAIN_SHADERS_ROOT "terrain.frag.spv",
    });
}

void WorldRenderer::setupPipelines(vk::Format swapchain_format)
{
  auto& pipelines = etna::get_context().getPipelineManager();
  heightPipeline = pipelines.createComputePipeline("terrain_height", {});
  terrainPipeline = pipelines.createGraphicsPipeline(
    "terrain_surface",
    etna::GraphicsPipeline::CreateInfo{
      .rasterizationConfig =
        vk::PipelineRasterizationStateCreateInfo{
          .polygonMode = vk::PolygonMode::eFill,
          .cullMode = vk::CullModeFlagBits::eNone,
          .frontFace = vk::FrontFace::eCounterClockwise,
          .lineWidth = 1.0f,
        },
      .fragmentShaderOutput =
        {
          .colorAttachmentFormats = {swapchain_format},
          .depthAttachmentFormat = vk::Format::eD32Sfloat,
        },
    });
}

void WorldRenderer::update(const FramePacket& packet)
{
  const float aspect = static_cast<float>(resolution.x) / static_cast<float>(resolution.y);
  terrainParams.projView = packet.mainCam.projTm(aspect) * packet.mainCam.viewTm();
  terrainParams.eye = glm::vec4(packet.mainCam.position, 1.0f);
}

void WorldRenderer::drawGui()
{
  ImGui::Begin("Terrain");
  ImGui::TextUnformatted("Right click: mouse look. WASD: move. R/F: vertical. Shift: fast.");
  ImGui::SliderFloat("Base frequency", &noiseParams.shape.x, 0.5f, 12.0f);
  ImGui::SliderFloat("Lacunarity", &noiseParams.shape.y, 1.5f, 3.5f);
  ImGui::SliderFloat("Gain", &noiseParams.shape.z, 0.2f, 0.8f);
  ImGui::SliderFloat("Island radius", &noiseParams.shape.w, 0.4f, 0.95f);
  int octaves = static_cast<int>(noiseParams.other.x);
  if (ImGui::SliderInt("Octaves", &octaves, 1, 10))
    noiseParams.other.x = static_cast<float>(octaves);
  int seed = static_cast<int>(noiseParams.other.y);
  if (ImGui::InputInt("Seed", &seed))
    noiseParams.other.y = static_cast<float>(seed);
  if (ImGui::Button("Regenerate heightmap"))
    regenerate = true;
  ImGui::Separator();
  ImGui::SliderFloat("Terrain height", &terrainParams.options.x, 1.0f, 50.0f);
  ImGui::SliderFloat("Material tiling", &terrainParams.options.y, 1.0f, 64.0f);
  ImGui::SliderFloat("Normal detail", &terrainParams.options.z, 0.0f, 2.0f);
  ImGui::SliderFloat("Exposure", &terrainParams.options.w, 0.2f, 3.0f);
  float direction[3] = {terrainParams.light.x, terrainParams.light.y, terrainParams.light.z};
  if (ImGui::SliderFloat3("Sun direction", direction, -1.0f, 1.0f))
    terrainParams.light =
      glm::vec4(direction[0], direction[1], direction[2], terrainParams.light.w);
  ImGui::SliderFloat("Sun intensity", &terrainParams.light.w, 0.0f, 8.0f);
  ImGui::End();
}

void WorldRenderer::renderWorld(
  vk::CommandBuffer cmd_buf, vk::Image target_image, vk::ImageView target_image_view)
{
  if (regenerate)
  {
    auto info = etna::get_shader_program("terrain_height");
    auto set = etna::create_descriptor_set(
      info.getDescriptorLayoutId(0),
      cmd_buf,
      {etna::Binding{0, heightMap.genBinding({}, vk::ImageLayout::eGeneral)}});
    etna::flush_barriers(cmd_buf);
    cmd_buf.bindPipeline(vk::PipelineBindPoint::eCompute, heightPipeline.getVkPipeline());
    cmd_buf.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute,
      heightPipeline.getVkPipelineLayout(),
      0,
      {set.getVkSet()},
      {});
    cmd_buf.pushConstants<NoiseParams>(
      heightPipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eCompute, 0, {noiseParams});
    cmd_buf.dispatch(kHeightSize / 16, kHeightSize / 16, 1);
    regenerate = false;
  }

  auto info = etna::get_shader_program("terrain_surface");
  const auto arrayView = etna::Image::ViewParams{.type = vk::ImageViewType::e2DArray};
  auto set = etna::create_descriptor_set(
    info.getDescriptorLayoutId(0),
    cmd_buf,
    {etna::Binding{
       0, heightMap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
     etna::Binding{
       1,
       materialTextures[0].genBinding(
         materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
     etna::Binding{
       2,
       materialTextures[1].genBinding(
         materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
     etna::Binding{
       3,
       materialTextures[2].genBinding(
         materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)}});
  etna::flush_barriers(cmd_buf);
  etna::RenderTargetState renderTargets(
    cmd_buf,
    {{0, 0}, {resolution.x, resolution.y}},
    {{.image = target_image, .view = target_image_view}},
    {.image = mainViewDepth.get(), .view = mainViewDepth.getView({})});
  cmd_buf.bindPipeline(vk::PipelineBindPoint::eGraphics, terrainPipeline.getVkPipeline());
  cmd_buf.bindDescriptorSets(
    vk::PipelineBindPoint::eGraphics,
    terrainPipeline.getVkPipelineLayout(),
    0,
    {set.getVkSet()},
    {});
  cmd_buf.pushConstants<TerrainParams>(
    terrainPipeline.getVkPipelineLayout(),
    vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
    0,
    {terrainParams});
  cmd_buf.draw(256u * 256u * 6u, 1, 0, 0);
}
