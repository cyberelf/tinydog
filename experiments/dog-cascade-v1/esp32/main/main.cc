#include "freertos/FreeRTOS.h"
#include "driver/i2s_std.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "esp_heap_caps.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "cascade.hpp"
#include "golden.hpp"
#include "expected.hpp"
extern const unsigned char slot0[] asm("_binary_slot0_tflite_start");
static const char *TAG = "dog";
static Cascade pipe_dog;
alignas(16) static uint8_t arena[kArena];
static int16_t pcm[320];
static int32_t samples[160];
static tflite::MicroMutableOpResolver<4> resolver;
static tflite::MicroInterpreter *runner;
static int8_t *data;
static int windows = 0, calls = 0;
static bool infer(int g, Decision &d) {
    if (runner->Invoke() != kTfLiteOk)
        return false;
    ++calls;
    d = decide(g, runner->output(0)->data.int8);
    return true;
}
static bool selftest() {
    // Exercise both passes and skips on a deterministic signal before I2S starts.
    int n = 0;
    uint32_t rnd = 123;
    for (int i = 0; i < kTestFrames; i++) {
        generate_test_frame(i, pcm, rnd);
        int g = 0;
        int use = pipe_dog.feed(pcm, data, g);
        if (i < 49 || (i + 1) % 25) {
            if (use != -1)
                return false;
            continue;
        }
        if (use < 0 || use != (g >= kPass))
            return false;
        int expected = DOG_RAW ? reference_pcm[n] : reference_mel[n];
        if (g != expected) {
            ESP_LOGE(TAG, "gate mismatch %d %d %d", n, g, expected);
            return false;
        }
        if (use) {
            Decision d;
            if (!infer(g, d))
                return false;
            for (int j = 0; j < 5; j++) {
                int actual = runner->output(0)->data.int8[j];
                if (abs(actual - reference_logits[n][j]) > 3) {
                    ESP_LOGE(TAG, "logit mismatch %d %d %d %d", n, j, actual,
                             reference_logits[n][j]);
                    return false;
                }
            }
        }
        n++;
    }
    ESP_LOGI(TAG, "SELFTEST OK model=%s raw=%d target=%d windows=%d calls=%d arena=%u object=%u",
             kModelName, DOG_RAW, DOG_RECALL, n, calls, unsigned(runner->arena_used_bytes()),
             unsigned(sizeof pipe_dog));
    pipe_dog.reset();
    calls = 0;
    return true;
}
extern "C" void app_main() {
    if (resolver.AddConv2D() != kTfLiteOk || resolver.AddFullyConnected() != kTfLiteOk ||
        resolver.AddReshape() != kTfLiteOk || resolver.AddAveragePool2D() != kTfLiteOk) {
        ESP_LOGE(TAG, "op registration failed");
        return;
    }
    const auto *model = tflite::GetModel(slot0);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "schema");
        return;
    }
    static tflite::MicroInterpreter engine(model, resolver, arena, sizeof arena);
    runner = &engine;
    if (runner->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "tensor allocation failed");
        return;
    }
    auto *x = runner->input(0);
    auto *y = runner->output(0);
    if (x->type != kTfLiteInt8 || x->bytes != 3136 || x->params.zero_point != -1 ||
        x->params.scale != 0.007843137718737125f || y->type != kTfLiteInt8 || y->bytes != 5 ||
        y->params.scale != kScale || y->params.zero_point != kZero) {
        ESP_LOGE(TAG, "wrong detector");
        return;
    }
    data = x->data.int8;
    pipe_dog.init();
    if (!selftest()) {
        ESP_LOGE(TAG, "SELFTEST FAILED");
        return;
    }
    i2s_chan_handle_t rx;
    i2s_chan_config_t chan = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan.dma_desc_num = 30;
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
    ESP_ERROR_CHECK(i2s_channel_enable(rx));
    ESP_LOGI(TAG, "ready gate_cut=%d internal_free=%u", kPass,
             unsigned(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
    int pos = 0;
    unsigned peak = 0;
    for (;;) {
        size_t bytes = 0;
        esp_err_t err = i2s_channel_read(rx, samples, sizeof samples, &bytes, portMAX_DELAY);
        if (err != ESP_OK || !bytes || bytes % 4) {
            ESP_LOGW(TAG, "audio gap, resetting");
            pipe_dog.reset();
            pos = 0;
            continue;
        }
        for (size_t j = 0; j < bytes / 4; j++) {
            pcm[pos++] = (int16_t)(samples[j] >> 16);
            if (pos < 320)
                continue;
            pos = 0;
            int g = 0;
            auto start = esp_timer_get_time();
            int use = pipe_dog.feed(pcm, data, g);
            auto split = esp_timer_get_time();
            Decision d = {0, 0, DOG_RECALL == 990 ? 0 : -1};
            if (use == 1 && !infer(g, d)) {
                ESP_LOGE(TAG, "invoke failed");
                return;
            }
            auto end = esp_timer_get_time();
            peak = std::max(peak, (unsigned)(end - start));
            if (use < 0)
                continue;
            ++windows;
            ESP_LOGI(TAG,
                     "windows=%d calls=%d pass=%d gate=%d dog=%d fused=%d pre_us=%u net_us=%u "
                     "peak_frame_us=%u stack_free=%u",
                     windows, calls, use, g, d.fixed, d.fused, unsigned(split - start),
                     unsigned(end - split), peak, unsigned(uxTaskGetStackHighWaterMark(nullptr)));
        }
    }
}
