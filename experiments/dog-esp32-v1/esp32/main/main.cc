#include <algorithm>
#include <cmath>
#include <cstring>
#include "driver/i2s_std.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "frontend.hpp"
#include "head.hpp"

extern const unsigned char dog_model[] asm("_binary_dog_tflite_start");
using namespace tinydog;
static const char *TAG = "dog90";
#ifdef TINYDOG_CACHE_BYTES
static constexpr size_t state_bytes = TINYDOG_CACHE_BYTES;
static MelStream<48> front;
#else
static constexpr size_t state_bytes = 12288;
static HalfStream front;
#endif
static TimeHead context;
static tflite::MicroMutableOpResolver<4> resolver;
static tflite::MicroInterpreter *engine;
static bool primed;
static int32_t chunk[160];
static volatile bool overflow = false;

static bool IRAM_ATTR overrun(i2s_chan_handle_t, i2s_event_data_t *, void *) {
    overflow = true;
    return false;
}
static void reset() {
    front.reset();
    context.reset();
    primed = false;
    memset(engine->input(1)->data.int8, kStateZero, state_bytes);
}
static bool setup() {
    if (resolver.AddConv2D() != kTfLiteOk || resolver.AddDepthwiseConv2D() != kTfLiteOk ||
        resolver.AddAveragePool2D() != kTfLiteOk || resolver.AddConcatenation() != kTfLiteOk)
        return false;
    auto *model = tflite::GetModel(dog_model);
    if (model->version() != TFLITE_SCHEMA_VERSION)
        return false;
#ifdef TINYDOG_CACHE_BYTES
    constexpr size_t work_bytes = TINYDOG_WORK_KIB * 1024;
    constexpr size_t persistent_bytes = TINYDOG_PERSISTENT_KIB * 1024;
#else
    constexpr size_t work_bytes = 104 * 1024;
    constexpr size_t persistent_bytes = 60 * 1024;
#endif
    constexpr auto caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
    ESP_LOGI(TAG, "largest block %u", unsigned(heap_caps_get_largest_free_block(caps)));
    auto *work = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, work_bytes, caps));
    auto *state = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, persistent_bytes, caps));
    if (!work || !state)
        return false;
    auto *alloc = tflite::MicroAllocator::Create(state, persistent_bytes, work, work_bytes);
    if (!alloc)
        return false;
    static tflite::MicroInterpreter interpreter(model, resolver, alloc);
    engine = &interpreter;
    if (engine->AllocateTensors() != kTfLiteOk || engine->inputs_size() != 2 ||
        engine->outputs_size() != 2)
        return false;
    auto ok = [](const TfLiteTensor *a, int n, int zero, float scale) {
        return a && a->type == kTfLiteInt8 && int(a->bytes) == n &&
               a->params.zero_point == zero && a->params.scale == scale;
    };
    if (!ok(engine->input(0), 3072, kInputZero, kInputScale) ||
        !ok(engine->input(1), state_bytes, kStateZero, kStateScale) ||
        !ok(engine->output(0), 6 * kChannels, kOutputZero, kOutputScale) ||
        !ok(engine->output(1), state_bytes, kStateZero, kStateScale))
        return false;
    front.init();
    reset();
    ESP_LOGI(TAG, "arena=%u reserved=%u front=%u history=%u free=%u",
             unsigned(engine->arena_used_bytes()), unsigned(work_bytes + persistent_bytes),
             unsigned(sizeof front), unsigned(sizeof context),
             unsigned(heap_caps_get_free_size(caps)));
    return true;
}
// 0 means warm-up, 1 means a new decision, -1 is an error.
static int invoke(float &score) {
    auto *t = engine->input(0)->data.int8;
    for (int i = 0; i < 48; ++i)
        for (int j = 0; j < 64; ++j)
            *t++ = kMel[int(front.latest_half(i)[j]) + 128];
    if (engine->Invoke() != kTfLiteOk)
        return -1;
    memcpy(engine->input(1)->data.int8, engine->output(1)->data.int8, state_bytes);
    if (!primed) {
        primed = true;
        return 0;
    }
    score = context.score(engine->output(0)->data.int8);
    return 1;
}
static bool selftest() {
    uint32_t rnd = 37681;
    float score = 0;
    int ticks = 0;
    for (int i = 0; i < 32000; ++i) {
        rnd = rnd * 1664525u + 1013904223u;
        int x = (int(rnd >> 16) - 32768) / (i < 16000 ? 5 : 29);
        if (i > 7100 && i < 18600)
            x += ((i / 25) % 2 ? 4200 : -4200);
        bool ready = front.push(int16_t(x));
        if (ready != ((i + 1) % 8000 == 0))
            return false;
        if (!ready)
            continue;
        const int result = invoke(score);
        if (result != (ticks > 0 ? 1 : 0))
            return false;
        if (ticks > 0) {
            ESP_LOGI(TAG, "check=%d score=%.4f expected=%.4f", ticks, score,
                     kExpected[ticks - 1]);
            if (!std::isfinite(score) || fabsf(score - kExpected[ticks - 1]) > .35f)
                return false;
        }
        ++ticks;
        vTaskDelay(1);
    }
    reset();
    return ticks == 4;
}
extern "C" void app_main() {
    if (!setup() || !selftest()) {
        ESP_LOGE(TAG, "SELFTEST FAILED");
        return;
    }
    ESP_LOGI(TAG, "SELFTEST OK");
    i2s_chan_handle_t rx;
    i2s_chan_config_t chan = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan.dma_desc_num = 54;
    chan.dma_frame_num = 160;
    ESP_ERROR_CHECK(i2s_new_channel(&chan, nullptr, &rx));
    i2s_std_config_t cfg = {};
    cfg.clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(16000);
    cfg.slot_cfg =
        I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO);
    cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;
    cfg.gpio_cfg.mclk = I2S_GPIO_UNUSED;
    cfg.gpio_cfg.bclk = GPIO_NUM_26;
    cfg.gpio_cfg.ws = GPIO_NUM_25;
    cfg.gpio_cfg.dout = I2S_GPIO_UNUSED;
    cfg.gpio_cfg.din = GPIO_NUM_33;
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx, &cfg));
    i2s_event_callbacks_t cb = {};
    cb.on_recv_q_ovf = overrun;
    ESP_ERROR_CHECK(i2s_channel_register_event_callback(rx, &cb, nullptr));
    ESP_ERROR_CHECK(i2s_channel_enable(rx));
    ESP_LOGI(TAG, "ready free=%u", unsigned(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
    for (;;) {
        size_t n = 0;
        auto rc = i2s_channel_read(rx, chunk, sizeof chunk, &n, portMAX_DELAY);
        if (rc != ESP_OK || n == 0 || n % 4 || overflow) {
            ESP_LOGW(TAG, "audio gap, discarding history");
            overflow = false;
            reset();
            continue;
        }
        for (size_t i = 0; i < n / 4; ++i) {
            if (!front.push(int16_t(chunk[i] >> 16)))
                continue;
            float score = 0;
            auto start = esp_timer_get_time();
            int result = invoke(score);
            unsigned us = unsigned(esp_timer_get_time() - start);
            if (result < 0) {
                ESP_LOGE(TAG, "inference failed");
                return;
            }
            if (us >= 500000)
                ESP_LOGW(TAG, "slow inference %u us", us);
            if (result && !overflow)
                ESP_LOGI(TAG, "dog=%d home=%d voice=%d score=%.4f net_us=%u", score >= kUnified,
                         score >= kHome, score >= kVoice, score, us);
        }
    }
}
