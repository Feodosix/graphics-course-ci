#include "App.hpp"

#include <tracy/Tracy.hpp>
#include "gui/ImGuiRenderer.hpp"

App::App()
{
  glm::uvec2 initialRes = {1280, 720};
  mainWindow = windowing.createWindow(OsWindow::CreateInfo{
    .resolution = initialRes,
    .resizeable = true,
    .refreshCb = [this]() { drawFrame(); },
    .resizeCb =
      [this](glm::uvec2 res) {
        if (res.x != 0 && res.y != 0)
          renderer->recreateSwapchain(res);
      },
  });

  renderer = std::make_unique<Renderer>(initialRes);
  renderer->initVulkan(windowing.getRequiredVulkanInstanceExtensions());
  auto surface = mainWindow->createVkSurface(etna::get_context().getInstance());
  renderer->initFrameDelivery(
    std::move(surface), [window = mainWindow.get()]() { return window->getResolution(); });
  ImGuiRenderer::enableImGuiForWindow(mainWindow->native());
  mainCam.lookAt({0, 18, 32}, {0, 3, 0}, {0, 1, 0});
}

void App::run()
{
  double lastTime = windowing.getTime();
  while (!mainWindow->isBeingClosed())
  {
    const double currTime = windowing.getTime();
    const float dt = static_cast<float>(currTime - lastTime);
    lastTime = currTime;
    windowing.poll();
    processInput(dt);
    drawFrame();
    FrameMark;
  }
}

void App::processInput(float dt)
{
  if (mainWindow->keyboard[KeyboardKey::kEscape] == ButtonState::Falling)
    mainWindow->askToClose();

  if (mainWindow->mouse[MouseButton::mbRight] == ButtonState::Rising)
    mainWindow->captureMouse = !mainWindow->captureMouse;

  const float speed = is_held_down(mainWindow->keyboard[KeyboardKey::kLeftShift])
    ? camMoveSpeed * 4.0f
    : camMoveSpeed;
  glm::vec3 direction{0.0f};
  const auto& kb = mainWindow->keyboard;
  if (is_held_down(kb[KeyboardKey::kW]))
    direction += mainCam.forward();
  if (is_held_down(kb[KeyboardKey::kS]))
    direction -= mainCam.forward();
  if (is_held_down(kb[KeyboardKey::kA]))
    direction -= mainCam.right();
  if (is_held_down(kb[KeyboardKey::kD]))
    direction += mainCam.right();
  if (is_held_down(kb[KeyboardKey::kR]))
    direction += mainCam.up();
  if (is_held_down(kb[KeyboardKey::kF]))
    direction -= mainCam.up();
  if (glm::length(direction) > 0.0f)
    mainCam.move(glm::normalize(direction) * speed * dt);
  if (mainWindow->captureMouse)
    rotateCam(mainCam, mainWindow->mouse);
  renderer->debugInput(kb);
}

void App::drawFrame()
{
  renderer->update(FramePacket{
    .mainCam = mainCam,
    .currentTime = static_cast<float>(windowing.getTime()),
  });
  renderer->drawFrame();
}

void App::moveCam(Camera& cam, const Keyboard& kb, float dt)
{
  (void)cam;
  (void)kb;
  (void)dt;
}

void App::rotateCam(Camera& cam, const Mouse& ms)
{
  cam.rotate(-camRotateSpeed * ms.capturedPosDelta.y, -camRotateSpeed * ms.capturedPosDelta.x);
  cam.fov = glm::clamp(cam.fov - zoomSensitivity * ms.scrollDelta.y, 1.0f, 120.0f);
}
