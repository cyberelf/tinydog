#pragma once
#include "capture.hpp"
#include "driver/uart.h"

namespace {
constexpr uart_port_t output_port = UART_NUM_1;
static bool uart_output(void *, const uint8_t *data, unsigned n) {
    return uart_write_bytes(output_port, data, n) == int(n);
}

static tinydog::Recorder recorder(uart_output, nullptr);
static_assert(tinydog::kUnified == tinydog::kLow, "Wrong V5 profile");

struct Probe {
    uint32_t fingerprint = 2166136261u;
    unsigned bytes = 0;
    static bool collect(void *cookie, const uint8_t *data, unsigned n) {
        Probe &probe = *static_cast<Probe *>(cookie);
        probe.bytes += n;
        for (unsigned i = 0; i < n; ++i)
            probe.fingerprint = (probe.fingerprint ^ data[i]) * 16777619u;
        return true;
    }
};

static bool configure_recorder() {
    uart_config_t cfg = {};
    cfg.baud_rate = 921600;
    cfg.data_bits = UART_DATA_8_BITS;
    cfg.parity = UART_PARITY_DISABLE;
    cfg.stop_bits = UART_STOP_BITS_1;
    cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
    cfg.source_clk = UART_SCLK_DEFAULT;
    ESP_ERROR_CHECK(uart_param_config(output_port, &cfg));
    ESP_ERROR_CHECK(uart_set_pin(output_port, GPIO_NUM_17, UART_PIN_NO_CHANGE,
                                 UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));
    // One selection can release 16,032 bytes every half second.
    ESP_ERROR_CHECK(uart_driver_install(output_port, 256, 20000, 0, nullptr, 0));

    Probe probe;
    tinydog::Recorder test(Probe::collect, &probe);
    constexpr auto caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_32BIT;
    for (int page = 0; page < tinydog::kPages; ++page) {
        auto *p = static_cast<uint32_t *>(heap_caps_malloc(
            tinydog::kPageWords * sizeof(uint32_t), caps));
        if (!p) {
            ESP_LOGE("bout", "allocation failed on page %d, free=%u", page,
                     unsigned(heap_caps_get_free_size(caps)));
            return false;
        }
        test.page(page, p);
        recorder.page(page, p);
    }
    // The startup waveform goes only to a local checksum, never to the output port.
    if (!test.gap()) return false;
    for (int block = 0; block < 18; ++block) {
        for (int i = 0; i < tinydog::kHop; ++i) {
            int16_t x = int16_t((block * tinydog::kHop + i) * 13 - 321);
            if (test.push(x) != (i == tinydog::kHop - 1)) return false;
        }
        tinydog::Evidence e{};
        float score = block == 6 ? 0.f : -10.f;
        if (!test.advance(block != 0, score, e) || e.notify != (block == 6)) return false;
    }
    if (!test.finish()) return false;
    ESP_LOGI("bout", "capture bytes=%u fingerprint=%08x state=%u pcm=%u free8=%u",
             probe.bytes, unsigned(probe.fingerprint), unsigned(sizeof recorder),
             unsigned(tinydog::kPages * tinydog::kPageWords * 4),
             unsigned(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)));
    if (probe.bytes != 144352 || probe.fingerprint != 0xfdb129b1u) return false;
    return recorder.gap();
}
}  // namespace
