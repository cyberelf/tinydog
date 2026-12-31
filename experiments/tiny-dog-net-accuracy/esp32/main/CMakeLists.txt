set(profile_dir "${CMAKE_CURRENT_LIST_DIR}/../profiles/${DOG_PROFILE}")
file(GLOB model_files "${profile_dir}/*.tflite")
idf_component_register(SRCS "main.cc" INCLUDE_DIRS "${profile_dir}"
                       REQUIRES esp_driver_i2s esp_timer
                       EMBED_FILES ${model_files})
