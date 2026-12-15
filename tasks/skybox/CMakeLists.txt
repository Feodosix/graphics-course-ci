add_executable(skybox
  main.cpp
  App.cpp
  Renderer.cpp
  WorldRenderer.cpp
)

target_link_libraries(skybox
  PRIVATE glfw etna glm::glm wsi gui render_utils
)

target_add_shaders(skybox
  shaders/heightmap.comp
  shaders/terrain.vert
  shaders/terrain.frag
  shaders/skybox.comp
  shaders/clouds.comp
  shaders/fullscreen.vert
  shaders/lighting.frag
)
