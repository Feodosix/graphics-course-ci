add_executable(tessellation
  main.cpp
  App.cpp
  Renderer.cpp
  WorldRenderer.cpp
)

target_link_libraries(tessellation
  PRIVATE glfw etna glm::glm wsi gui render_utils
)

target_add_shaders(tessellation
  shaders/heightmap.comp
  shaders/terrain.vert
  shaders/terrain.frag
  shaders/rock.vert
  shaders/rock.frag
  shaders/grass_generate.comp
  shaders/grass.vert
  shaders/grass.tesc
  shaders/grass.tese
  shaders/grass_fixed.vert
  shaders/grass.frag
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
