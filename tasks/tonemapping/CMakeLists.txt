add_executable(tonemapping
  main.cpp
  App.cpp
  Renderer.cpp
  WorldRenderer.cpp
)

target_link_libraries(tonemapping
  PRIVATE glfw etna glm::glm wsi gui render_utils
)

target_add_shaders(tonemapping
  shaders/heightmap.comp
  shaders/terrain.vert
  shaders/terrain.frag
  shaders/skybox.comp
  shaders/clouds.comp
  shaders/fullscreen.vert
  shaders/lighting.frag
  shaders/luminance_extrema.comp
  shaders/luminance_histogram.comp
  shaders/luminance_histogram_shared.comp
  shaders/auto_exposure.comp
  shaders/post.frag
)
