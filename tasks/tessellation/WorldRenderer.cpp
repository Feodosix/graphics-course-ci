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
#include <etna/Profiling.hpp>
#include <etna/RenderTargetStates.hpp>
#include <glm/ext.hpp>
#include <imgui.h>

namespace
{
constexpr uint32_t kHeightSize = 1024;
constexpr uint32_t kMaterialSize = 512;
constexpr uint32_t kMipLevels = 10;
constexpr uint32_t kMaterialCount = 4;
constexpr uint32_t kSkySize = 2048;
constexpr uint32_t kCloudSize = 512;
constexpr uint32_t kLutSize = 32;
constexpr uint32_t kHistogramBins = 128;
constexpr uint32_t kShadowSize = 4096;
constexpr uint32_t kGrassGridSize = 160;
constexpr uint32_t kGrassIndexCount = 24;
constexpr vk::Format kHdrFormat = vk::Format::eB10G11R11UfloatPack32;
} // namespace

void WorldRenderer::allocateDepth(glm::uvec2 swapchain_resolution)
{
  resolution = swapchain_resolution;
  mainViewDepth = etna::get_context().createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{resolution.x, resolution.y, 1},
    .name = "terrain_depth",
    .format = vk::Format::eD32Sfloat,
    .imageUsage =
      vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
  });
  gbufferAlbedo = etna::get_context().createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{resolution.x, resolution.y, 1},
    .name = "skybox_gbuffer_albedo_roughness",
    .format = vk::Format::eR8G8B8A8Unorm,
    .imageUsage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
  });
  gbufferNormal = etna::get_context().createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{resolution.x, resolution.y, 1},
    .name = "skybox_gbuffer_normal_metallic",
    .format = vk::Format::eR16G16B16A16Sfloat,
    .imageUsage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
  });
  hdrImage = etna::get_context().createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{resolution.x, resolution.y, 1},
    .name = "tonemapping_hdr",
    .format = kHdrFormat,
    .imageUsage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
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
  shadowMap = ctx.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{kShadowSize, kShadowSize, 1},
    .name = "sun_shadow_map",
    .format = vk::Format::eD32Sfloat,
    .imageUsage =
      vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
  });
  skyCube = ctx.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{kSkySize, kSkySize, 1},
    .name = "baked_sky_cubemap",
    .format = vk::Format::eR16G16B16A16Sfloat,
    .imageUsage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
    .layers = 6,
    .flags = vk::ImageCreateFlagBits::eCubeCompatible,
  });
  cloudCube = ctx.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{kCloudSize, kCloudSize, 1},
    .name = "cloud_transmittance_cubemap",
    .format = vk::Format::eR16G16B16A16Sfloat,
    .imageUsage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
    .layers = 6,
    .flags = vk::ImageCreateFlagBits::eCubeCompatible,
  });
  colorLut = ctx.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{kLutSize, kLutSize, kLutSize},
    .name = "tonemapping_color_lut",
    .format = vk::Format::eR8G8B8A8Unorm,
    .imageUsage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
    .type = vk::ImageType::e3D,
  });
  extremaBuffer = ctx.createBuffer(etna::Buffer::CreateInfo{
    .size = 2 * sizeof(uint32_t),
    .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
    .name = "luminance_extrema",
  });
  histogramBuffer = ctx.createBuffer(etna::Buffer::CreateInfo{
    .size = kHistogramBins * sizeof(uint32_t),
    .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
    .name = "luminance_histogram",
  });
  exposureBuffer = ctx.createBuffer(etna::Buffer::CreateInfo{
    .size = sizeof(float),
    .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
    .name = "adapted_exposure",
  });
  grassInstances = ctx.createBuffer(etna::Buffer::CreateInfo{
    .size = kGrassGridSize * kGrassGridSize * 2 * sizeof(glm::vec4),
    .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer,
    .name = "visible_grass_instances",
  });
  grassIndirect = ctx.createBuffer(etna::Buffer::CreateInfo{
    .size = sizeof(vk::DrawIndexedIndirectCommand),
    .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer |
      vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eTransferDst,
    .name = "grass_indirect_command",
  });
  grassIndices = ctx.createBuffer(etna::Buffer::CreateInfo{
    .size = kGrassIndexCount * sizeof(std::uint16_t),
    .bufferUsage = vk::BufferUsageFlagBits::eIndexBuffer,
    .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
    .allocationCreate =
      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
    .name = "grass_blade_indices",
  });
  std::array<std::uint16_t, kGrassIndexCount> bladeIndices{};
  for (std::uint16_t segment = 0; segment < 4; ++segment)
  {
    const std::uint16_t base = segment * 2;
    const std::size_t offset = segment * 6;
    bladeIndices[offset + 0] = base;
    bladeIndices[offset + 1] = base + 1;
    bladeIndices[offset + 2] = base + 2;
    bladeIndices[offset + 3] = base + 1;
    bladeIndices[offset + 4] = base + 3;
    bladeIndices[offset + 5] = base + 2;
  }
  std::memcpy(grassIndices.data(), bladeIndices.data(), sizeof(bladeIndices));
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
  screenSampler = etna::Sampler(etna::Sampler::CreateInfo{
    .filter = vk::Filter::eNearest,
    .addressMode = vk::SamplerAddressMode::eClampToEdge,
    .name = "gbuffer_sampler",
  });
  shadowSampler = etna::Sampler(etna::Sampler::CreateInfo{
    .filter = vk::Filter::eNearest,
    .addressMode = vk::SamplerAddressMode::eClampToEdge,
    .name = "shadow_sampler",
  });
  skySampler = etna::Sampler(etna::Sampler::CreateInfo{
    .filter = vk::Filter::eLinear,
    .addressMode = vk::SamplerAddressMode::eClampToEdge,
    .name = "sky_cubemap_sampler",
  });
  lutSampler = etna::Sampler(etna::Sampler::CreateInfo{
    .filter = vk::Filter::eLinear,
    .addressMode = vk::SamplerAddressMode::eClampToEdge,
    .name = "color_lut_sampler",
  });
  uploadMaterialTextures();
  uploadColorLut();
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

void WorldRenderer::uploadColorLut()
{
  constexpr std::size_t byteCount = kLutSize * kLutSize * kLutSize * 4;
  std::vector<std::uint8_t> bytes(byteCount);
  std::ifstream file(GRAPHICS_COURSE_ROOT "/tasks/tessellation/lut.rgba", std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(byteCount)))
    throw std::runtime_error("Color LUT is missing or incomplete");

  auto& ctx = etna::get_context();
  auto staging = ctx.createBuffer(etna::Buffer::CreateInfo{
    .size = byteCount,
    .bufferUsage = vk::BufferUsageFlagBits::eTransferSrc,
    .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
    .allocationCreate =
      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
    .name = "color_lut_staging",
  });
  std::memcpy(staging.data(), bytes.data(), byteCount);
  auto oneShot = ctx.createOneShotCmdMgr();
  auto cmd = oneShot->start();
  ETNA_CHECK_VK_RESULT(cmd.begin(vk::CommandBufferBeginInfo{}));
  etna::set_state(
    cmd,
    colorLut.get(),
    vk::PipelineStageFlagBits2::eTransfer,
    vk::AccessFlagBits2::eTransferWrite,
    vk::ImageLayout::eTransferDstOptimal,
    vk::ImageAspectFlagBits::eColor);
  etna::flush_barriers(cmd);
  auto copy = vk::BufferImageCopy2{
    .bufferOffset = 0,
    .bufferRowLength = 0,
    .bufferImageHeight = 0,
    .imageSubresource =
      vk::ImageSubresourceLayers{
        .aspectMask = vk::ImageAspectFlagBits::eColor,
        .mipLevel = 0,
        .baseArrayLayer = 0,
        .layerCount = 1,
      },
    .imageOffset = vk::Offset3D{0, 0, 0},
    .imageExtent = vk::Extent3D{kLutSize, kLutSize, kLutSize},
  };
  cmd.copyBufferToImage2(vk::CopyBufferToImageInfo2{
    .srcBuffer = staging.get(),
    .dstImage = colorLut.get(),
    .dstImageLayout = vk::ImageLayout::eTransferDstOptimal,
    .regionCount = 1,
    .pRegions = &copy,
  });
  etna::set_state(
    cmd,
    colorLut.get(),
    vk::PipelineStageFlagBits2::eFragmentShader,
    vk::AccessFlagBits2::eShaderSampledRead,
    vk::ImageLayout::eShaderReadOnlyOptimal,
    vk::ImageAspectFlagBits::eColor);
  etna::flush_barriers(cmd);
  ETNA_CHECK_VK_RESULT(cmd.end());
  oneShot->submitAndWait(std::move(cmd));
}

void WorldRenderer::loadShaders()
{
  etna::create_program("skybox_height", {TESSELLATION_SHADERS_ROOT "heightmap.comp.spv"});
  etna::create_program("skybox_bake", {TESSELLATION_SHADERS_ROOT "skybox.comp.spv"});
  etna::create_program("skybox_clouds", {TESSELLATION_SHADERS_ROOT "clouds.comp.spv"});
  etna::create_program("skybox_depth", {TESSELLATION_SHADERS_ROOT "terrain.vert.spv"});
  etna::create_program("shadowmap_depth", {TESSELLATION_SHADERS_ROOT "terrain.vert.spv"});
  etna::create_program("shadowmap_rock_depth", {TESSELLATION_SHADERS_ROOT "rock.vert.spv"});
  etna::create_program(
    "shadowmap_rock_surface",
    {TESSELLATION_SHADERS_ROOT "rock.vert.spv", TESSELLATION_SHADERS_ROOT "rock.frag.spv"});
  etna::create_program("grass_generate", {TESSELLATION_SHADERS_ROOT "grass_generate.comp.spv"});
  etna::create_program(
    "grass_surface",
    {TESSELLATION_SHADERS_ROOT "grass.vert.spv",
     TESSELLATION_SHADERS_ROOT "grass.tesc.spv",
     TESSELLATION_SHADERS_ROOT "grass.tese.spv",
     TESSELLATION_SHADERS_ROOT "grass.frag.spv"});
  etna::create_program(
    "grass_fixed",
    {TESSELLATION_SHADERS_ROOT "grass_fixed.vert.spv", TESSELLATION_SHADERS_ROOT "grass.frag.spv"});
  etna::create_program(
    "skybox_surface",
    {
      TESSELLATION_SHADERS_ROOT "terrain.vert.spv",
      TESSELLATION_SHADERS_ROOT "terrain.frag.spv",
    });
  etna::create_program(
    "skybox_lighting",
    {
      TESSELLATION_SHADERS_ROOT "fullscreen.vert.spv",
      TESSELLATION_SHADERS_ROOT "lighting.frag.spv",
    });
  etna::create_program(
    "tonemapping_extrema", {TESSELLATION_SHADERS_ROOT "luminance_extrema.comp.spv"});
  etna::create_program(
    "tonemapping_histogram", {TESSELLATION_SHADERS_ROOT "luminance_histogram.comp.spv"});
  etna::create_program(
    "tonemapping_histogram_shared",
    {TESSELLATION_SHADERS_ROOT "luminance_histogram_shared.comp.spv"});
  etna::create_program(
    "tonemapping_exposure", {TESSELLATION_SHADERS_ROOT "auto_exposure.comp.spv"});
  etna::create_program(
    "tonemapping_post",
    {
      TESSELLATION_SHADERS_ROOT "fullscreen.vert.spv",
      TESSELLATION_SHADERS_ROOT "post.frag.spv",
    });
}

void WorldRenderer::setupPipelines(vk::Format swapchain_format)
{
  auto& pipelines = etna::get_context().getPipelineManager();
  heightPipeline = pipelines.createComputePipeline("skybox_height", {});
  skyPipeline = pipelines.createComputePipeline("skybox_bake", {});
  cloudPipeline = pipelines.createComputePipeline("skybox_clouds", {});
  extremaPipeline = pipelines.createComputePipeline("tonemapping_extrema", {});
  histogramPipeline = pipelines.createComputePipeline("tonemapping_histogram", {});
  sharedHistogramPipeline = pipelines.createComputePipeline("tonemapping_histogram_shared", {});
  exposurePipeline = pipelines.createComputePipeline("tonemapping_exposure", {});
  grassGeneratePipeline = pipelines.createComputePipeline("grass_generate", {});
  depthPipeline = pipelines.createGraphicsPipeline(
    "skybox_depth",
    etna::GraphicsPipeline::CreateInfo{
      .rasterizationConfig =
        vk::PipelineRasterizationStateCreateInfo{
          .polygonMode = vk::PolygonMode::eFill,
          .cullMode = vk::CullModeFlagBits::eNone,
          .frontFace = vk::FrontFace::eCounterClockwise,
          .lineWidth = 1.0f,
        },
      .blendingConfig = {.attachments = {}, .logicOp = vk::LogicOp::eCopy},
      .fragmentShaderOutput = {.depthAttachmentFormat = vk::Format::eD32Sfloat},
    });
  shadowPipeline = pipelines.createGraphicsPipeline(
    "shadowmap_depth",
    etna::GraphicsPipeline::CreateInfo{
      .rasterizationConfig =
        vk::PipelineRasterizationStateCreateInfo{
          .polygonMode = vk::PolygonMode::eFill,
          .cullMode = vk::CullModeFlagBits::eNone,
          .frontFace = vk::FrontFace::eCounterClockwise,
          .lineWidth = 1.0f,
        },
      .blendingConfig = {.attachments = {}, .logicOp = vk::LogicOp::eCopy},
      .fragmentShaderOutput = {.depthAttachmentFormat = vk::Format::eD32Sfloat},
    });
  rockDepthPipeline = pipelines.createGraphicsPipeline(
    "shadowmap_rock_depth",
    etna::GraphicsPipeline::CreateInfo{
      .rasterizationConfig =
        vk::PipelineRasterizationStateCreateInfo{
          .polygonMode = vk::PolygonMode::eFill,
          .cullMode = vk::CullModeFlagBits::eNone,
          .frontFace = vk::FrontFace::eCounterClockwise,
          .lineWidth = 1.0f,
        },
      .blendingConfig = {.attachments = {}, .logicOp = vk::LogicOp::eCopy},
      .fragmentShaderOutput = {.depthAttachmentFormat = vk::Format::eD32Sfloat},
    });
  terrainPipeline =
    pipelines
      .createGraphicsPipeline(
        "skybox_surface",
        etna::GraphicsPipeline::CreateInfo{
          .rasterizationConfig =
            vk::PipelineRasterizationStateCreateInfo{
              .polygonMode = vk::PolygonMode::eFill,
              .cullMode = vk::CullModeFlagBits::eNone,
              .frontFace = vk::FrontFace::eCounterClockwise,
              .lineWidth = 1.0f,
            },
          .blendingConfig =
            {.attachments = std::vector<vk::PipelineColorBlendAttachmentState>(
               2,
               vk::PipelineColorBlendAttachmentState{
                 .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                   vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA}),
             .logicOp = vk::LogicOp::eCopy},
          .depthConfig =
            {
              .depthTestEnable = vk::True,
              .depthWriteEnable = vk::False,
              .depthCompareOp = vk::CompareOp::eEqual,
              .maxDepthBounds = 1.0f,
            },
          .fragmentShaderOutput =
            {
              .colorAttachmentFormats =
                {vk::Format::eR8G8B8A8Unorm, vk::Format::eR16G16B16A16Sfloat},
              .depthAttachmentFormat = vk::Format::eD32Sfloat,
            },
        });
  rockSurfacePipeline =
    pipelines
      .createGraphicsPipeline(
        "shadowmap_rock_surface",
        etna::GraphicsPipeline::CreateInfo{
          .rasterizationConfig =
            vk::PipelineRasterizationStateCreateInfo{
              .polygonMode = vk::PolygonMode::eFill,
              .cullMode = vk::CullModeFlagBits::eNone,
              .frontFace = vk::FrontFace::eCounterClockwise,
              .lineWidth = 1.0f,
            },
          .blendingConfig =
            {.attachments = std::vector<vk::PipelineColorBlendAttachmentState>(
               2,
               vk::PipelineColorBlendAttachmentState{
                 .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                   vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA}),
             .logicOp = vk::LogicOp::eCopy},
          .depthConfig =
            {
              .depthTestEnable = vk::True,
              .depthWriteEnable = vk::False,
              .depthCompareOp = vk::CompareOp::eEqual,
              .maxDepthBounds = 1.0f,
            },
          .fragmentShaderOutput =
            {
              .colorAttachmentFormats =
                {vk::Format::eR8G8B8A8Unorm, vk::Format::eR16G16B16A16Sfloat},
              .depthAttachmentFormat = vk::Format::eD32Sfloat,
            },
        });
  grassSurfacePipeline =
    pipelines
      .createGraphicsPipeline(
        "grass_surface",
        etna::GraphicsPipeline::CreateInfo{
          .inputAssemblyConfig = {.topology = vk::PrimitiveTopology::ePatchList},
          .tessellationConfig = {.patchControlPoints = 3},
          .rasterizationConfig =
            vk::PipelineRasterizationStateCreateInfo{
              .polygonMode = vk::PolygonMode::eFill,
              .cullMode = vk::CullModeFlagBits::eNone,
              .frontFace = vk::FrontFace::eCounterClockwise,
              .lineWidth = 1.0f,
            },
          .blendingConfig =
            {.attachments = std::vector<vk::PipelineColorBlendAttachmentState>(
               2,
               vk::PipelineColorBlendAttachmentState{
                 .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                   vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA}),
             .logicOp = vk::LogicOp::eCopy},
          .depthConfig =
            {
              .depthTestEnable = vk::True,
              .depthWriteEnable = vk::True,
              .depthCompareOp = vk::CompareOp::eLessOrEqual,
              .maxDepthBounds = 1.0f,
            },
          .fragmentShaderOutput =
            {
              .colorAttachmentFormats =
                {vk::Format::eR8G8B8A8Unorm, vk::Format::eR16G16B16A16Sfloat},
              .depthAttachmentFormat = vk::Format::eD32Sfloat,
            },
        });
  grassFixedPipeline =
    pipelines
      .createGraphicsPipeline(
        "grass_fixed",
        etna::GraphicsPipeline::CreateInfo{
          .rasterizationConfig =
            {
              .polygonMode = vk::PolygonMode::eFill,
              .cullMode = vk::CullModeFlagBits::eNone,
              .frontFace = vk::FrontFace::eCounterClockwise,
              .lineWidth = 1.0f,
            },
          .blendingConfig =
            {.attachments = std::vector<vk::PipelineColorBlendAttachmentState>(
               2,
               vk::PipelineColorBlendAttachmentState{
                 .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                   vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA}),
             .logicOp = vk::LogicOp::eCopy},
          .depthConfig =
            {
              .depthTestEnable = vk::True,
              .depthWriteEnable = vk::True,
              .depthCompareOp = vk::CompareOp::eLessOrEqual,
              .maxDepthBounds = 1.0f,
            },
          .fragmentShaderOutput =
            {
              .colorAttachmentFormats =
                {vk::Format::eR8G8B8A8Unorm, vk::Format::eR16G16B16A16Sfloat},
              .depthAttachmentFormat = vk::Format::eD32Sfloat,
            },
        });
  lightingPipeline = pipelines.createGraphicsPipeline(
    "skybox_lighting",
    etna::GraphicsPipeline::CreateInfo{
      .depthConfig =
        {
          .depthTestEnable = vk::False,
          .depthWriteEnable = vk::False,
          .depthCompareOp = vk::CompareOp::eAlways,
        },
      .fragmentShaderOutput = {.colorAttachmentFormats = {kHdrFormat}},
    });
  postPipeline = pipelines.createGraphicsPipeline(
    "tonemapping_post",
    etna::GraphicsPipeline::CreateInfo{
      .depthConfig =
        {
          .depthTestEnable = vk::False,
          .depthWriteEnable = vk::False,
          .depthCompareOp = vk::CompareOp::eAlways,
        },
      .fragmentShaderOutput = {.colorAttachmentFormats = {swapchain_format}},
    });
}

void WorldRenderer::update(const FramePacket& packet)
{
  const float aspect = static_cast<float>(resolution.x) / static_cast<float>(resolution.y);
  terrainParams.projView = packet.mainCam.projTm(aspect) * packet.mainCam.viewTm();
  terrainParams.eye = glm::vec4(packet.mainCam.position, 1.0f);
  lightingParams.invProjView = glm::inverse(terrainParams.projView);
  lightingParams.eye = terrainParams.eye;
  lightingParams.light = terrainParams.light;
  lightingParams.options.x = terrainParams.options.w;
  const float dt = packet.currentTime - lastFrameTime;
  exposureParams.timing.x = std::clamp(dt, 0.0f, 0.1f);
  lastFrameTime = packet.currentTime;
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
  ImGui::End();

  ImGui::Begin("Tone mapping");
  bool toneMapping = postParams.options.x > 0.5f;
  bool colorGrading = postParams.options.y > 0.5f;
  ImGui::Checkbox("Tone mapping", &toneMapping);
  ImGui::Checkbox("Color grading", &colorGrading);
  postParams.options.x = toneMapping ? 1.0f : 0.0f;
  postParams.options.y = colorGrading ? 1.0f : 0.0f;
  ImGui::SliderFloat("Exposure compensation", &postParams.options.z, 0.25f, 4.0f);
  ImGui::Checkbox("Shared histogram", &sharedHistogram);
  ImGui::End();

  ImGui::Begin("Sun shadows");
  ImGui::SliderFloat("Depth bias", &shadowBias, 0.0f, 0.005f, "%.5f");
  ImGui::SliderFloat("Slope bias", &shadowSlopeBias, 0.0f, 0.02f, "%.5f");
  ImGui::End();

  ImGui::Begin("Grass");
  ImGui::SliderFloat("Density", &grassParams.shape.x, 0.0f, 1.0f);
  ImGui::SliderFloat("Blade height", &grassParams.shape.y, 0.3f, 3.0f);
  ImGui::SliderFloat("Draw distance", &grassParams.shape.z, 10.0f, 80.0f);
  ImGui::SliderFloat2("Wind direction", &grassParams.wind.x, -1.0f, 1.0f);
  ImGui::SliderFloat("Wind strength", &grassParams.wind.z, 0.0f, 1.5f);
  ImGui::SliderFloat("Wind speed", &grassParams.wind.w, 0.0f, 8.0f);
  bool useTessellation = grassParams.tess.z > 0.5f;
  if (ImGui::Checkbox("Tessellate blades", &useTessellation))
    grassParams.tess.z = useTessellation ? 1.0f : 0.0f;
  ImGui::SliderFloat("Max tessellation", &grassParams.tess.x, 1.0f, 16.0f, "%.0f");
  ImGui::SliderFloat("LOD start distance", &grassParams.tess.y, 1.0f, 60.0f);
  ImGui::Text("Frame time: %.2f ms", 1000.0f / ImGui::GetIO().Framerate);
  ImGui::End();

  ImGui::Begin("Skybox");
  bool changed = false;
  changed |= ImGui::SliderFloat3("Sun direction", &skyParams.sun.x, -1.0f, 1.0f);
  changed |= ImGui::SliderFloat("Sun intensity", &skyParams.sun.w, 0.0f, 8.0f);
  changed |= ImGui::ColorEdit3("Horizon", &skyParams.horizon.x);
  changed |= ImGui::ColorEdit3("Zenith", &skyParams.zenith.x);
  changed |= ImGui::SliderFloat("Cloudiness", &skyParams.cloud.x, 0.0f, 1.0f);
  changed |= ImGui::SliderFloat("Cloud density", &skyParams.cloud.y, 0.001f, 0.08f);
  changed |= ImGui::SliderFloat("Cloud scale", &skyParams.cloud.z, 100.0f, 2000.0f);
  changed |= ImGui::SliderFloat("Cloud seed", &skyParams.cloud.w, 0.0f, 100.0f);
  changed |= ImGui::SliderFloat("Layer bottom", &skyParams.layer.x, 20.0f, 500.0f);
  changed |= ImGui::SliderFloat("Layer top", &skyParams.layer.y, 50.0f, 800.0f);
  skyParams.layer.y = std::max(skyParams.layer.y, skyParams.layer.x + 1.0f);
  int raySteps = static_cast<int>(skyParams.layer.z);
  if (ImGui::SliderInt("Ray steps", &raySteps, 1, 128))
  {
    skyParams.layer.z = static_cast<float>(raySteps);
    changed = true;
  }
  int shadowSteps = static_cast<int>(skyParams.layer.w);
  if (ImGui::SliderInt("Shadow steps", &shadowSteps, 1, 16))
  {
    skyParams.layer.w = static_cast<float>(shadowSteps);
    changed = true;
  }
  if (ImGui::Button("Rebake sky"))
    changed = true;
  if (glm::dot(glm::vec3(skyParams.sun), glm::vec3(skyParams.sun)) < 0.0001f)
  {
    skyParams.sun.y = 1.0f;
    changed = true;
  }
  if (changed)
    rebakeSky = true;
  terrainParams.light = skyParams.sun;
  ImGui::End();
}

void WorldRenderer::renderWorld(
  vk::CommandBuffer cmd_buf, vk::Image target_image, vk::ImageView target_image_view)
{
  lightingParams.light = terrainParams.light;
  lightingParams.options.x = terrainParams.options.w;
  lightingParams.shadow = glm::vec4(shadowBias, shadowSlopeBias, 0.0f, 0.0f);
  const glm::vec3 sunDir = glm::normalize(glm::vec3(skyParams.sun));
  glm::mat4 lightProjection = glm::orthoRH_ZO(-100.0f, 100.0f, -100.0f, 100.0f, 1.0f, 400.0f);
  lightProjection[1][1] *= -1.0f;
  const glm::vec3 lightUp =
    std::abs(sunDir.y) > 0.98f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
  shadowProjView = lightProjection * glm::lookAtRH(sunDir * 180.0f, glm::vec3(0.0f), lightUp);
  grassParams.projView = terrainParams.projView;
  grassParams.eye = glm::vec4(glm::vec3(terrainParams.eye), terrainParams.options.x);
  grassParams.shape.w = lastFrameTime;
  if (regenerate)
  {
    auto info = etna::get_shader_program("skybox_height");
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

  if (rebakeSky)
  {
    auto cloudInfo = etna::get_shader_program("skybox_clouds");
    auto cloudSet = etna::create_descriptor_set(
      cloudInfo.getDescriptorLayoutId(0),
      cmd_buf,
      {etna::Binding{
        0,
        cloudCube.genBinding(
          {},
          vk::ImageLayout::eGeneral,
          etna::Image::ViewParams{.type = vk::ImageViewType::e2DArray})}});
    etna::flush_barriers(cmd_buf);
    cmd_buf.bindPipeline(vk::PipelineBindPoint::eCompute, cloudPipeline.getVkPipeline());
    cmd_buf.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute,
      cloudPipeline.getVkPipelineLayout(),
      0,
      {cloudSet.getVkSet()},
      {});
    cmd_buf.pushConstants<SkyParams>(
      cloudPipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eCompute, 0, {skyParams});
    cmd_buf.dispatch(kCloudSize / 8, kCloudSize / 8, 6);

    auto info = etna::get_shader_program("skybox_bake");
    auto set = etna::create_descriptor_set(
      info.getDescriptorLayoutId(0),
      cmd_buf,
      {etna::Binding{
         0,
         skyCube.genBinding(
           {},
           vk::ImageLayout::eGeneral,
           etna::Image::ViewParams{.type = vk::ImageViewType::e2DArray})},
       etna::Binding{
         1,
         cloudCube.genBinding(
           skySampler.get(),
           vk::ImageLayout::eShaderReadOnlyOptimal,
           etna::Image::ViewParams{.type = vk::ImageViewType::eCube})}});
    etna::flush_barriers(cmd_buf);
    cmd_buf.bindPipeline(vk::PipelineBindPoint::eCompute, skyPipeline.getVkPipeline());
    cmd_buf.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, skyPipeline.getVkPipelineLayout(), 0, {set.getVkSet()}, {});
    cmd_buf.pushConstants<SkyParams>(
      skyPipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eCompute, 0, {skyParams});
    cmd_buf.dispatch(kSkySize / 8, kSkySize / 8, 6);
    rebakeSky = false;
  }

  etna::set_state(
    cmd_buf,
    grassIndirect.get(),
    vk::PipelineStageFlagBits2::eTransfer,
    vk::AccessFlagBits2::eTransferWrite);
  etna::flush_barriers(cmd_buf);
  cmd_buf.fillBuffer(grassIndirect.get(), 0, sizeof(vk::DrawIndexedIndirectCommand), 0);
  etna::set_state(
    cmd_buf,
    grassIndirect.get(),
    vk::PipelineStageFlagBits2::eComputeShader,
    vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite);
  etna::set_state(
    cmd_buf,
    grassInstances.get(),
    vk::PipelineStageFlagBits2::eComputeShader,
    vk::AccessFlagBits2::eShaderStorageWrite);
  auto grassGenerateInfo = etna::get_shader_program("grass_generate");
  auto grassGenerateSet = etna::create_descriptor_set(
    grassGenerateInfo.getDescriptorLayoutId(0),
    cmd_buf,
    {etna::Binding{
       0, heightMap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
     etna::Binding{
       1,
       materialTextures[2].genBinding(
         materialSampler.get(),
         vk::ImageLayout::eShaderReadOnlyOptimal,
         etna::Image::ViewParams{.type = vk::ImageViewType::e2DArray})},
     etna::Binding{2, grassInstances.genBinding()},
     etna::Binding{3, grassIndirect.genBinding()}});
  etna::flush_barriers(cmd_buf);
  cmd_buf.bindPipeline(vk::PipelineBindPoint::eCompute, grassGeneratePipeline.getVkPipeline());
  cmd_buf.bindDescriptorSets(
    vk::PipelineBindPoint::eCompute,
    grassGeneratePipeline.getVkPipelineLayout(),
    0,
    {grassGenerateSet.getVkSet()},
    {});
  cmd_buf.pushConstants<GrassParams>(
    grassGeneratePipeline.getVkPipelineLayout(),
    vk::ShaderStageFlagBits::eCompute,
    0,
    {grassParams});
  cmd_buf.dispatch(kGrassGridSize / 16, kGrassGridSize / 16, 1);
  etna::set_state(
    cmd_buf,
    grassInstances.get(),
    vk::PipelineStageFlagBits2::eVertexShader,
    vk::AccessFlagBits2::eShaderStorageRead);
  etna::set_state(
    cmd_buf,
    grassIndirect.get(),
    vk::PipelineStageFlagBits2::eDrawIndirect,
    vk::AccessFlagBits2::eIndirectCommandRead);

  const auto arrayView = etna::Image::ViewParams{.type = vk::ImageViewType::e2DArray};
  auto depthInfo = etna::get_shader_program("skybox_depth");
  auto depthSet = etna::create_descriptor_set(
    depthInfo.getDescriptorLayoutId(0),
    cmd_buf,
    {etna::Binding{
      0, heightMap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)}});
  auto rockDepthInfo = etna::get_shader_program("shadowmap_rock_depth");
  auto rockDepthSet = etna::create_descriptor_set(
    rockDepthInfo.getDescriptorLayoutId(0),
    cmd_buf,
    {etna::Binding{
      0, heightMap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)}});
  auto grassSurfaceInfo = etna::get_shader_program("grass_surface");
  auto grassSurfaceSet = etna::create_descriptor_set(
    grassSurfaceInfo.getDescriptorLayoutId(0),
    cmd_buf,
    {etna::Binding{0, grassInstances.genBinding()}});
  auto drawRocks =
    [&](etna::GraphicsPipeline& pipeline, const auto& descriptorSet, const TerrainParams& params) {
      cmd_buf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline.getVkPipeline());
      cmd_buf.bindDescriptorSets(
        vk::PipelineBindPoint::eGraphics,
        pipeline.getVkPipelineLayout(),
        0,
        {descriptorSet.getVkSet()},
        {});
      cmd_buf.pushConstants<TerrainParams>(
        pipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eVertex, 0, {params});
      cmd_buf.draw(24, 32u * 32u, 0, 0);
    };
  auto drawGrass =
    [&](etna::GraphicsPipeline& pipeline, const auto& descriptorSet, const GrassParams& params) {
      cmd_buf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline.getVkPipeline());
      cmd_buf.bindDescriptorSets(
        vk::PipelineBindPoint::eGraphics,
        pipeline.getVkPipelineLayout(),
        0,
        {descriptorSet.getVkSet()},
        {});
      cmd_buf.bindIndexBuffer(grassIndices.get(), 0, vk::IndexType::eUint16);
      const auto stages = grassParams.tess.z > 0.5f
        ? vk::ShaderStageFlags{vk::ShaderStageFlagBits::eTessellationControl} |
          vk::ShaderStageFlagBits::eTessellationEvaluation
        : vk::ShaderStageFlags{vk::ShaderStageFlagBits::eVertex};
      cmd_buf.pushConstants<GrassParams>(pipeline.getVkPipelineLayout(), stages, 0, {params});
      cmd_buf.drawIndexedIndirect(
        grassIndirect.get(), 0, 1, sizeof(vk::DrawIndexedIndirectCommand));
    };
  etna::set_state(
    cmd_buf,
    grassIndices.get(),
    vk::PipelineStageFlagBits2::eVertexInput,
    vk::AccessFlagBits2::eIndexRead);
  etna::flush_barriers(cmd_buf);
  {
    TerrainParams lightTerrainParams = terrainParams;
    lightTerrainParams.projView = shadowProjView;
    etna::RenderTargetState shadowTarget(
      cmd_buf,
      {{0, 0}, {kShadowSize, kShadowSize}},
      {},
      {.image = shadowMap.get(), .view = shadowMap.getView({})});
    cmd_buf.bindPipeline(vk::PipelineBindPoint::eGraphics, shadowPipeline.getVkPipeline());
    cmd_buf.bindDescriptorSets(
      vk::PipelineBindPoint::eGraphics,
      shadowPipeline.getVkPipelineLayout(),
      0,
      {depthSet.getVkSet()},
      {});
    cmd_buf.pushConstants<TerrainParams>(
      shadowPipeline.getVkPipelineLayout(),
      vk::ShaderStageFlagBits::eVertex,
      0,
      {lightTerrainParams});
    cmd_buf.draw(256u * 256u * 6u, 1, 0, 0);
    drawRocks(rockDepthPipeline, rockDepthSet, lightTerrainParams);
  }
  {
    etna::RenderTargetState depthTarget(
      cmd_buf,
      {{0, 0}, {resolution.x, resolution.y}},
      {},
      {.image = mainViewDepth.get(), .view = mainViewDepth.getView({})});
    cmd_buf.bindPipeline(vk::PipelineBindPoint::eGraphics, depthPipeline.getVkPipeline());
    cmd_buf.bindDescriptorSets(
      vk::PipelineBindPoint::eGraphics,
      depthPipeline.getVkPipelineLayout(),
      0,
      {depthSet.getVkSet()},
      {});
    cmd_buf.pushConstants<TerrainParams>(
      depthPipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eVertex, 0, {terrainParams});
    cmd_buf.draw(256u * 256u * 6u, 1, 0, 0);
    drawRocks(rockDepthPipeline, rockDepthSet, terrainParams);
  }

  auto surfaceInfo = etna::get_shader_program("skybox_surface");
  auto surfaceSet = etna::create_descriptor_set(
    surfaceInfo.getDescriptorLayoutId(0),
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
  auto rockSurfaceInfo = etna::get_shader_program("shadowmap_rock_surface");
  auto rockSurfaceSet = etna::create_descriptor_set(
    rockSurfaceInfo.getDescriptorLayoutId(0),
    cmd_buf,
    {etna::Binding{
      0, heightMap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)}});
  etna::flush_barriers(cmd_buf);
  {
    etna::RenderTargetState gbufferTarget(
      cmd_buf,
      {{0, 0}, {resolution.x, resolution.y}},
      {{.image = gbufferAlbedo.get(), .view = gbufferAlbedo.getView({})},
       {.image = gbufferNormal.get(), .view = gbufferNormal.getView({})}},
      {.image = mainViewDepth.get(),
       .view = mainViewDepth.getView({}),
       .loadOp = vk::AttachmentLoadOp::eLoad});
    cmd_buf.bindPipeline(vk::PipelineBindPoint::eGraphics, terrainPipeline.getVkPipeline());
    cmd_buf.bindDescriptorSets(
      vk::PipelineBindPoint::eGraphics,
      terrainPipeline.getVkPipelineLayout(),
      0,
      {surfaceSet.getVkSet()},
      {});
    cmd_buf.pushConstants<TerrainParams>(
      terrainPipeline.getVkPipelineLayout(),
      vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
      0,
      {terrainParams});
    cmd_buf.draw(256u * 256u * 6u, 1, 0, 0);
    drawRocks(rockSurfacePipeline, rockSurfaceSet, terrainParams);
    if (grassParams.tess.z > 0.5f)
      drawGrass(grassSurfacePipeline, grassSurfaceSet, grassParams);
    else
    {
      auto fixedInfo = etna::get_shader_program("grass_fixed");
      auto fixedSet = etna::create_descriptor_set(
        fixedInfo.getDescriptorLayoutId(0),
        cmd_buf,
        {etna::Binding{0, grassInstances.genBinding()}});
      drawGrass(grassFixedPipeline, fixedSet, grassParams);
    }
  }

  auto lightInfo = etna::get_shader_program("skybox_lighting");
  auto lightSet = etna::create_descriptor_set(
    lightInfo.getDescriptorLayoutId(0),
    cmd_buf,
    {etna::Binding{
       0, gbufferAlbedo.genBinding(screenSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
     etna::Binding{
       1, gbufferNormal.genBinding(screenSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
     etna::Binding{
       2,
       mainViewDepth.genBinding(
         screenSampler.get(), vk::ImageLayout::eDepthStencilReadOnlyOptimal)},
     etna::Binding{
       3,
       skyCube.genBinding(
         skySampler.get(),
         vk::ImageLayout::eShaderReadOnlyOptimal,
         etna::Image::ViewParams{.type = vk::ImageViewType::eCube})},
     etna::Binding{
       4,
       shadowMap.genBinding(shadowSampler.get(), vk::ImageLayout::eDepthStencilReadOnlyOptimal)}});
  etna::flush_barriers(cmd_buf);
  {
    etna::RenderTargetState lightingTarget(
      cmd_buf,
      {{0, 0}, {resolution.x, resolution.y}},
      {{.image = hdrImage.get(), .view = hdrImage.getView({})}},
      {});
    cmd_buf.bindPipeline(vk::PipelineBindPoint::eGraphics, lightingPipeline.getVkPipeline());
    cmd_buf.bindDescriptorSets(
      vk::PipelineBindPoint::eGraphics,
      lightingPipeline.getVkPipelineLayout(),
      0,
      {lightSet.getVkSet()},
      {});
    cmd_buf.pushConstants<LightingParams>(
      lightingPipeline.getVkPipelineLayout(),
      vk::ShaderStageFlagBits::eFragment,
      0,
      {lightingParams});
    cmd_buf.draw(3, 1, 0, 0);
  }

  etna::set_state(
    cmd_buf,
    extremaBuffer.get(),
    vk::PipelineStageFlagBits2::eTransfer,
    vk::AccessFlagBits2::eTransferWrite);
  etna::set_state(
    cmd_buf,
    histogramBuffer.get(),
    vk::PipelineStageFlagBits2::eTransfer,
    vk::AccessFlagBits2::eTransferWrite);
  if (initializeExposure)
    etna::set_state(
      cmd_buf,
      exposureBuffer.get(),
      vk::PipelineStageFlagBits2::eTransfer,
      vk::AccessFlagBits2::eTransferWrite);
  etna::flush_barriers(cmd_buf);
  cmd_buf.fillBuffer(extremaBuffer.get(), 0, sizeof(uint32_t), 0xffffffffu);
  cmd_buf.fillBuffer(extremaBuffer.get(), sizeof(uint32_t), sizeof(uint32_t), 0u);
  cmd_buf.fillBuffer(histogramBuffer.get(), 0, VK_WHOLE_SIZE, 0u);
  if (initializeExposure)
  {
    cmd_buf.fillBuffer(exposureBuffer.get(), 0, VK_WHOLE_SIZE, 0u);
    initializeExposure = false;
  }

  etna::set_state(
    cmd_buf,
    extremaBuffer.get(),
    vk::PipelineStageFlagBits2::eComputeShader,
    vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite);
  etna::set_state(
    cmd_buf,
    histogramBuffer.get(),
    vk::PipelineStageFlagBits2::eComputeShader,
    vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite);
  etna::flush_barriers(cmd_buf);
  auto extremaInfo = etna::get_shader_program("tonemapping_extrema");
  auto extremaSet = etna::create_descriptor_set(
    extremaInfo.getDescriptorLayoutId(0),
    cmd_buf,
    {etna::Binding{
       0, hdrImage.genBinding(screenSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
     etna::Binding{1, extremaBuffer.genBinding()}});
  etna::flush_barriers(cmd_buf);
  cmd_buf.bindPipeline(vk::PipelineBindPoint::eCompute, extremaPipeline.getVkPipeline());
  cmd_buf.bindDescriptorSets(
    vk::PipelineBindPoint::eCompute,
    extremaPipeline.getVkPipelineLayout(),
    0,
    {extremaSet.getVkSet()},
    {});
  const uint32_t groupsX = (resolution.x + 15u) / 16u;
  const uint32_t groupsY = (resolution.y + 15u) / 16u;
  cmd_buf.dispatch(groupsX, groupsY, 1);

  etna::set_state(
    cmd_buf,
    extremaBuffer.get(),
    vk::PipelineStageFlagBits2::eComputeShader,
    vk::AccessFlagBits2::eShaderStorageRead);
  etna::flush_barriers(cmd_buf);
  const char* histogramName =
    sharedHistogram ? "tonemapping_histogram_shared" : "tonemapping_histogram";
  auto histogramInfo = etna::get_shader_program(histogramName);
  auto histogramSet = etna::create_descriptor_set(
    histogramInfo.getDescriptorLayoutId(0),
    cmd_buf,
    {etna::Binding{
       0, hdrImage.genBinding(screenSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
     etna::Binding{1, extremaBuffer.genBinding()},
     etna::Binding{2, histogramBuffer.genBinding()}});
  etna::flush_barriers(cmd_buf);
  auto& selectedHistogramPipeline = sharedHistogram ? sharedHistogramPipeline : histogramPipeline;
  cmd_buf.bindPipeline(vk::PipelineBindPoint::eCompute, selectedHistogramPipeline.getVkPipeline());
  cmd_buf.bindDescriptorSets(
    vk::PipelineBindPoint::eCompute,
    selectedHistogramPipeline.getVkPipelineLayout(),
    0,
    {histogramSet.getVkSet()},
    {});
  if (sharedHistogram)
  {
    ETNA_PROFILE_GPU(cmd_buf, histogramShared);
    cmd_buf.dispatch(groupsX, groupsY, 1);
  }
  else
  {
    ETNA_PROFILE_GPU(cmd_buf, histogramGlobal);
    cmd_buf.dispatch(groupsX, groupsY, 1);
  }

  etna::set_state(
    cmd_buf,
    histogramBuffer.get(),
    vk::PipelineStageFlagBits2::eComputeShader,
    vk::AccessFlagBits2::eShaderStorageRead);
  etna::set_state(
    cmd_buf,
    exposureBuffer.get(),
    vk::PipelineStageFlagBits2::eComputeShader,
    vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite);
  etna::flush_barriers(cmd_buf);
  auto exposureInfo = etna::get_shader_program("tonemapping_exposure");
  auto exposureSet = etna::create_descriptor_set(
    exposureInfo.getDescriptorLayoutId(0),
    cmd_buf,
    {etna::Binding{0, extremaBuffer.genBinding()},
     etna::Binding{1, histogramBuffer.genBinding()},
     etna::Binding{2, exposureBuffer.genBinding()}});
  etna::flush_barriers(cmd_buf);
  cmd_buf.bindPipeline(vk::PipelineBindPoint::eCompute, exposurePipeline.getVkPipeline());
  cmd_buf.bindDescriptorSets(
    vk::PipelineBindPoint::eCompute,
    exposurePipeline.getVkPipelineLayout(),
    0,
    {exposureSet.getVkSet()},
    {});
  cmd_buf.pushConstants<ExposureParams>(
    exposurePipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eCompute, 0, {exposureParams});
  cmd_buf.dispatch(1, 1, 1);

  etna::set_state(
    cmd_buf,
    exposureBuffer.get(),
    vk::PipelineStageFlagBits2::eFragmentShader,
    vk::AccessFlagBits2::eShaderStorageRead);
  etna::flush_barriers(cmd_buf);
  auto postInfo = etna::get_shader_program("tonemapping_post");
  auto postSet = etna::create_descriptor_set(
    postInfo.getDescriptorLayoutId(0),
    cmd_buf,
    {etna::Binding{
       0, hdrImage.genBinding(screenSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
     etna::Binding{1, exposureBuffer.genBinding()},
     etna::Binding{
       2, colorLut.genBinding(lutSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)}});
  etna::flush_barriers(cmd_buf);
  {
    etna::RenderTargetState postTarget(
      cmd_buf,
      {{0, 0}, {resolution.x, resolution.y}},
      {{.image = target_image, .view = target_image_view}},
      {});
    cmd_buf.bindPipeline(vk::PipelineBindPoint::eGraphics, postPipeline.getVkPipeline());
    cmd_buf.bindDescriptorSets(
      vk::PipelineBindPoint::eGraphics,
      postPipeline.getVkPipelineLayout(),
      0,
      {postSet.getVkSet()},
      {});
    cmd_buf.pushConstants<PostParams>(
      postPipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eFragment, 0, {postParams});
    cmd_buf.draw(3, 1, 0, 0);
  }
}
