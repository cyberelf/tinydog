#include "freertos/FreeRTOS.h"
#include "frontend.hpp"
#include "driver/i2s_std.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "esp_heap_caps.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

struct Network {
    const unsigned char *data;
    Mode mode;
    bool breed;
    float weight;
    int n;
    int8_t golden[5];
};
#include "profile.hpp"

static const char *TAG = "dog";
static const char *const breeds[] = {"chihuahua", "gsd", "husky", "pitbull", "shibainu"};
static Frontend front;
alignas(16) static uint8_t arena[kArena];
static int32_t samples[160];
static tflite::MicroMutableOpResolver<4> resolver;
static unsigned peak_arena = 0;
constexpr int count = sizeof(nets) / sizeof(nets[0]);

// Extra reports never change the immediate per-window decision.
struct Trio {
    int64_t first = 0, last = 0;
    int count = 0;
    float sums[5] = {};
    void add(int64_t tick, const float *values) {
        if (count && tick - first > 750)
            count = 0;
        if (count && tick - last < 50)
            return;
        if (!count) {
            first = tick;
            std::fill(sums, sums + 5, 0.f);
        }
        last = tick;
        for (int i = 0; i < 5; ++i)
            sums[i] += values[i];
        if (++count == 3) {
            const int a = std::max_element(sums, sums + 5) - sums;
            sums[a] = -1.e30f;
            const int b = std::max_element(sums, sums + 5) - sums;
            ESP_LOGI(TAG, "trio top1=%s top2=%s", breeds[a], breeds[b]);
            count = 0;
        }
    }
};

// Three overlapping windows, spaced 500 ms apart. Report for the middle one.
struct Delayed {
    bool valid = false;
    float prev = 0, left = 0, tail = 0;
    void push(float now, const float *frames) {
        const float head = *std::max_element(frames, frames + 3);
        if (valid) {
            const float value = (1.f - kAlpha) * prev + kAlpha * std::max(left, head);
            ESP_LOGI(TAG, "lag500 score=%.5f dog=%d", double(value), int(value >= kDelayed));
        }
        left = valid ? tail : now;
        tail = *std::max_element(frames + 2, frames + 5);
        prev = now;
        valid = true;
    }
};
static Trio trio;
static Delayed delayed;
static int consecutive = 0;
static void updateAlert(float score) {
    if (score < kAlert)
        consecutive = 0;
    else if (consecutive < kConsecutive && ++consecutive == kConsecutive)
        ESP_LOGI(TAG, "alert dog=1");
}

// The interpreters reuse one contiguous arena; none of their tensor pointers escape.
static bool predict(bool check, int index = -1, int64_t tick = -1, bool context = false,
                    bool collect = false) {
    float score = 0, breed[5] = {}, frames[5] = {};
    const int64_t start = esp_timer_get_time();
    int which = 0;
    for (const auto &net : nets) {
        // One detector always occupies the first slot. Keep all outputs in diagnostic builds.
        if (net.breed && !check && index < 0 && score < kThreshold)
            break;
        const auto *model = tflite::GetModel(net.data);
        if (model->version() != TFLITE_SCHEMA_VERSION)
            return false;
        tflite::MicroInterpreter runner(model, resolver, arena, sizeof arena);
        if (runner.AllocateTensors() != kTfLiteOk)
            return false;
        peak_arena = std::max(peak_arena, unsigned(runner.arena_used_bytes()));
        TfLiteTensor *in = runner.input(0);
        if (in->type != kTfLiteInt8 || in->bytes != 49 * 64)
            return false;
        front.input(in->data.int8, in->params.scale, in->params.zero_point, net.mode);
        if (runner.Invoke() != kTfLiteOk)
            return false;
        TfLiteTensor *out = runner.output(0);
        if (out->type != kTfLiteInt8 || int(out->bytes) != net.n)
            return false;
        auto *z = out->data.int8;
        float max_val = -1.e30f, total = 0;
        for (int j = 0; j < net.n; j++) {
            if (check && abs(int(z[j]) - net.golden[j]) > 3) {
                ESP_LOGE(TAG, "model=%d output=%d expected=%d got=%d", which, j, net.golden[j], z[j]);
                return false;
            }
            float v = (int(z[j]) - out->params.zero_point) * out->params.scale;
            max_val = std::max(max_val, v);
            total += v;
            if (net.breed)
                breed[j] += net.weight * v;
            else
                frames[j] = v;
        }
        if (!net.breed)
            score += net.weight * (max_val * .75f + .25f * total / net.n);
        if (index >= 0) {
            ESP_LOGI(TAG, "window=%d net=%d logits=%d,%d,%d,%d,%d", index, which, z[0],
                     net.n > 1 ? z[1] : 0, net.n > 2 ? z[2] : 0, net.n > 3 ? z[3] : 0,
                     net.n > 4 ? z[4] : 0);
        }
        ++which;
    }
    if (check)
        return true;
    const int64_t cost = esp_timer_get_time() - start;
    if (index < 0 || context) {
        updateAlert(score);
#ifdef DOG_REPLAY
        ESP_LOGI(TAG, "stream tick=%lld value=%.6f", (long long)tick, double(score));
#endif
    }
    if (context)
        delayed.push(score, frames);
    if (collect && score >= kThreshold)
        trio.add(tick, breed);
    int first = std::max_element(breed, breed + 5) - breed;
    breed[first] = -1.e30f;
    int second = std::max_element(breed, breed + 5) - breed;
    bool dog = score >= kThreshold;
    ESP_LOGI(TAG, "score=%.4f top1=%s top2=%s inference_us=%lld", double(score),
             dog ? breeds[first] : "none", dog ? breeds[second] : "none", (long long)cost);
    return true;
}
extern "C" void app_main() {
    if (resolver.AddConv2D() != kTfLiteOk || resolver.AddAveragePool2D() != kTfLiteOk ||
        resolver.AddFullyConnected() != kTfLiteOk || resolver.AddReshape() != kTfLiteOk) {
        ESP_LOGE(TAG, "op registration failed");
        return;
    }
    front.init();
    uint32_t rnd = 123;
    for (int i = 0; i < 16000; i++) {
        rnd = 1664525u * rnd + 1013904223u;
        front.push(int16_t(int(rnd >> 16) - 32768));
    }
    if (!predict(true)) {
        ESP_LOGE(TAG, "self-test failed");
        return;
    }
    ESP_LOGI(TAG, "self-test passed models=%d arena_used=%u frontend=%u", count, peak_arena,
             unsigned(sizeof front));
#ifdef DOG_REPLAY
#include "replay.inc"
    for (int j = 0; j < 17; j++) {
        front.reset();
        for (int k = 0; k < 16000; k++)
            front.push(recordings[j][k]);
        if (!predict(false, numbers[j], (j - 14) * 50, false, j >= 14)) {
            ESP_LOGE(TAG, "replay failed");
            return;
        }
    }
    // The final four reference windows overlap. Feed each PCM sample only once.
    front.reset();
    int64_t frame = 0;
    for (int j = 17; j < 21; ++j) {
        for (int k = j == 17 ? 0 : 8000; k < 16000; ++k) {
            if (!front.push(recordings[j][k]))
                continue;
            const int64_t t = frame++;
            if (t % 25 != 0 && t % 25 != 12)
                continue;
            if (!predict(false, t % 25 == 0 ? numbers[j] : -1, t, t % 25 == 0, false)) {
                ESP_LOGE(TAG, "replay failed");
                return;
            }
        }
    }
    delayed = {};
    trio = {};
    consecutive = 0;
    ESP_LOGI(TAG, "replay done");
#endif
    front.reset();
    i2s_chan_handle_t rx;
    i2s_chan_config_t chan = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan.dma_desc_num = 30;
    chan.dma_frame_num = 160;
    ESP_ERROR_CHECK(i2s_new_channel(&chan, nullptr, &rx));
    i2s_std_config_t cfg = {};
    cfg.clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(16000);
    cfg.slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO);
    cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;
    cfg.gpio_cfg.mclk = I2S_GPIO_UNUSED;
    cfg.gpio_cfg.bclk = GPIO_NUM_26;
    cfg.gpio_cfg.ws = GPIO_NUM_25;
    cfg.gpio_cfg.dout = I2S_GPIO_UNUSED;
    cfg.gpio_cfg.din = GPIO_NUM_33;
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx, &cfg));
    ESP_ERROR_CHECK(i2s_channel_enable(rx));
    ESP_LOGI(TAG, "ready free_internal=%u", unsigned(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
    int64_t tick = 0; // units of one 20 ms mel hop
    while (true) {
        size_t bytes = 0;
        ESP_ERROR_CHECK(i2s_channel_read(rx, samples, sizeof samples, &bytes, portMAX_DELAY));
        for (size_t i = 0; i < bytes / sizeof(int32_t); i++) {
            if (front.push(int16_t(samples[i] >> 16))) {
                const int64_t t = tick++;
                if (t % 25 != 0 && t % 25 != 12)
                    continue;
                if (!predict(false, -1, t, t % 25 == 0, true)) {
                    ESP_LOGE(TAG, "invoke failed");
                    return;
                }
            }
        }
    }
}
