idf_component_register(SRCS "main.cc" INCLUDE_DIRS "." "../model"
                       REQUIRES esp_timer esp_driver_i2s EMBED_FILES "../model/dog.tflite")
target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off)
