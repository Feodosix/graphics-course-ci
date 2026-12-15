#include "Renderer.hpp"

#include <etna/Etna.hpp>
#include <etna/RenderTargetStates.hpp>
#include <etna/Profiling.hpp>
#include <imgui.h>
#include <gui/ImGuiRenderer.hpp>

Renderer::Renderer(glm::uvec2 res)
  : resolution{res}
{
}

void Renderer::initVulkan(std::span<const char*> instance_extensions)
{
  std::vector<const char*> instanceExtensions(
    instance_extensions.begin(), instance_extensions.end());
  std::vector<const char*> deviceExtensions{VK_KHR_SWAPCHAIN_EXTENSION_NAME};
  etna::initialize(etna::InitParams{
    .applicationName = "Grass Tessellation",
    .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
    .instanceExtensions = instanceExtensions,
    .deviceExtensions = deviceExtensions,
    .features =
      vk::PhysicalDeviceFeatures2{
        .features = vk::PhysicalDeviceFeatures{.tessellationShader = vk::True}},
    .numFramesInFlight = 2,
  });
}

void Renderer::initFrameDelivery(vk::UniqueSurfaceKHR surface, ResolutionProvider res_provider)
{
  auto& ctx = etna::get_context();
  resolutionProvider = std::move(res_provider);
  commandManager = ctx.createPerFrameCmdMgr();
  window = ctx.createWindow(etna::Window::CreateInfo{.surface = std::move(surface)});
  auto [w, h] = window->recreateSwapchain(etna::Window::DesiredProperties{
    .resolution = {resolution.x, resolution.y},
    .vsync = true,
    .autoGamma = false,
    .numFramesInFlight = static_cast<uint32_t>(commandManager->getCmdBufferCount()),
  });
  resolution = {w, h};
  worldRenderer = std::make_unique<WorldRenderer>();
  worldRenderer->allocateResources(resolution);
  worldRenderer->loadShaders();
  worldRenderer->setupPipelines(window->getCurrentFormat());
  guiRenderer = std::make_unique<ImGuiRenderer>(window->getCurrentFormat());
}

void Renderer::recreateSwapchain(glm::uvec2 res)
{
  auto& ctx = etna::get_context();
  ETNA_CHECK_VK_RESULT(ctx.getDevice().waitIdle());
  auto [w, h] = window->recreateSwapchain(etna::Window::DesiredProperties{
    .resolution = {res.x, res.y},
    .vsync = true,
    .autoGamma = false,
    .numFramesInFlight = static_cast<uint32_t>(commandManager->getCmdBufferCount()),
  });
  resolution = {w, h};
  worldRenderer->allocateDepth(resolution);
  worldRenderer->setupPipelines(window->getCurrentFormat());
}

void Renderer::debugInput(const Keyboard& kb)
{
  if (kb[KeyboardKey::kB] != ButtonState::Falling)
    return;
  const int result = std::system("cd " GRAPHICS_COURSE_ROOT
                                 "/build && cmake --build . --target tessellation_shaders");
  if (result == 0)
  {
    ETNA_CHECK_VK_RESULT(etna::get_context().getDevice().waitIdle());
    etna::reload_shaders();
  }
}

void Renderer::update(const FramePacket& packet)
{
  worldRenderer->update(packet);
}

void Renderer::drawFrame()
{
  guiRenderer->nextFrame();
  ImGui::NewFrame();
  worldRenderer->drawGui();
  ImGui::Render();

  auto currentCmdBuf = commandManager->acquireNext();
  etna::begin_frame();
  auto nextSwapchainImage = window->acquireNext();
  if (nextSwapchainImage)
  {
    auto [image, view, availableSem, readyForPresentSem] = *nextSwapchainImage;
    ETNA_CHECK_VK_RESULT(currentCmdBuf.begin(vk::CommandBufferBeginInfo{}));
    worldRenderer->renderWorld(currentCmdBuf, image, view);
    guiRenderer->render(
      currentCmdBuf, {{0, 0}, {resolution.x, resolution.y}}, image, view, ImGui::GetDrawData());
    etna::set_state(
      currentCmdBuf,
      image,
      vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      {},
      vk::ImageLayout::ePresentSrcKHR,
      vk::ImageAspectFlagBits::eColor);
    etna::flush_barriers(currentCmdBuf);
    ETNA_READ_BACK_GPU_PROFILING(currentCmdBuf);
    ETNA_CHECK_VK_RESULT(currentCmdBuf.end());
    auto renderingDone = commandManager->submit(
      std::move(currentCmdBuf), std::move(availableSem), std::move(readyForPresentSem));
    if (!window->present(std::move(renderingDone), view))
      nextSwapchainImage = std::nullopt;
  }
  etna::end_frame();
  if (!nextSwapchainImage)
  {
    auto res = resolutionProvider();
    if (res.x != 0 && res.y != 0)
      recreateSwapchain(res);
  }
}

Renderer::~Renderer()
{
  ETNA_CHECK_VK_RESULT(etna::get_context().getDevice().waitIdle());
}
