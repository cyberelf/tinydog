// Optional validation image only. The release image contains no fixture.
extern const unsigned char pcm_start[] asm("_binary_fixture_pcm_start");
extern const unsigned char pcm_end[] asm("_binary_fixture_pcm_end");
static void play_fixture() {
    reset();
    int samples = int(pcm_end - pcm_start) / 2;
    for (int i = 0; i < samples; ++i) {
        const int16_t x = int16_t(pcm_start[2*i] | int(pcm_start[2*i + 1]) << 8);
        bool ready = front.push(x);
        if (ready != recorder.push(x)) return;
        if (ready) {
            float s = 0;
            int rc = invoke(s);
            Evidence q{};
            if (rc < 0 || !recorder.advance(rc != 0, s, q)) return;
            ESP_LOGI("replay", "step=%d s=%.7f confirm=%d", (i+1)/8000, s, q.confirmed);
            vTaskDelay(1);
        }
    }
    if (recorder.finish() && uart_wait_tx_done(output_port, pdMS_TO_TICKS(3000))==ESP_OK)
        ESP_LOGI("replay", "fixture finished samples=%d", samples);
}
