#include "freertos/FreeRTOS.h"
#include "frontend.hpp"
#include "model_config.hpp"
#include "driver/i2s_std.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "esp_heap_caps.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

extern const unsigned char model_data[] asm("_binary_dog_tflite_start");
static const char* TAG="dog";
static const char* const breeds[]={"chihuahua","gsd","husky","pitbull","shibainu"};
static Frontend front;
alignas(16) static uint8_t arena[12*1024];
static int32_t samples[160];
static bool predict(tflite::MicroInterpreter &runner,bool check) {
    const int64_t start=esp_timer_get_time();
    TfLiteTensor *in=runner.input(0);
    front.input(in->data.int8,in->params.scale,in->params.zero_point);
    if(check) {
        int sum=0;
        for(int i=0;i<1568;++i)sum+=in->data.int8[i];
        ESP_LOGI(TAG,"input=%d,%d,%d,%d sum=%d",in->data.int8[0],in->data.int8[1],in->data.int8[2],in->data.int8[3],sum);
    }
    if(runner.Invoke()!=kTfLiteOk)return false;
    TfLiteTensor *out=runner.output(0);
    auto *z=out->data.int8;
    if(check) {
        ESP_LOGI(TAG,"selftest=%d,%d,%d,%d,%d,%d",z[0],z[1],z[2],z[3],z[4],z[5]);
        for(int j=0;j<6;j++)if(abs(int(z[j])-kExpected[j])>3)return false;
        return true;
    }
    const float dog=(int(z[0])-out->params.zero_point)*out->params.scale;
    int k=int(std::max_element(z+1,z+6)-(z+1));
    ESP_LOGI(TAG,"score=%.3f top1=%s invoke_us=%lld",double(dog),
        dog>=kThreshold?breeds[k]:"none",(long long)(esp_timer_get_time()-start));
    return true;
}
extern "C" void app_main() {
    static tflite::MicroMutableOpResolver<5> resolver;
    if(resolver.AddConv2D()!=kTfLiteOk || resolver.AddDepthwiseConv2D()!=kTfLiteOk ||
       resolver.AddAveragePool2D()!=kTfLiteOk || resolver.AddFullyConnected()!=kTfLiteOk ||
       resolver.AddReshape()!=kTfLiteOk) {ESP_LOGE(TAG,"op registration failed");return;}
    const tflite::Model *model=tflite::GetModel(model_data);
    if(model->version()!=TFLITE_SCHEMA_VERSION){ESP_LOGE(TAG,"schema mismatch");return;}
    static tflite::MicroInterpreter runner(model,resolver,arena,sizeof arena);
    if(runner.AllocateTensors()!=kTfLiteOk){ESP_LOGE(TAG,"tensor allocation failed");return;}
    if(runner.input(0)->type!=kTfLiteInt8 || runner.input(0)->bytes!=49*32 ||
       runner.output(0)->type!=kTfLiteInt8 || runner.output(0)->bytes!=6) {
        ESP_LOGE(TAG,"bad model IO");return;
    }
    front.init();
    uint32_t rnd=123;
    for(int n=0;n<16000;++n){
        rnd=1664525u*rnd+1013904223u;
        front.push(int16_t(int(rnd>>16)-32768));
    }
    ESP_LOGI(TAG,"arena_used=%u frontend=%u",unsigned(runner.arena_used_bytes()),unsigned(sizeof front));
    if(!predict(runner,true)){ESP_LOGE(TAG,"self-test failed");return;}
    ESP_LOGI(TAG,"self-test passed");
    front.reset();
    i2s_chan_handle_t rx;
    i2s_chan_config_t chan=I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0,I2S_ROLE_MASTER);
    chan.dma_desc_num=8;chan.dma_frame_num=160;
    ESP_ERROR_CHECK(i2s_new_channel(&chan,nullptr,&rx));
    i2s_std_config_t cfg={};
    cfg.clk_cfg=I2S_STD_CLK_DEFAULT_CONFIG(16000);
    cfg.slot_cfg=I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT,I2S_SLOT_MODE_MONO);
    cfg.slot_cfg.slot_mask=I2S_STD_SLOT_LEFT;
    cfg.gpio_cfg.mclk=I2S_GPIO_UNUSED;
    cfg.gpio_cfg.bclk=GPIO_NUM_26;cfg.gpio_cfg.ws=GPIO_NUM_25;
    cfg.gpio_cfg.dout=I2S_GPIO_UNUSED;cfg.gpio_cfg.din=GPIO_NUM_33;
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx,&cfg));
    ESP_ERROR_CHECK(i2s_channel_enable(rx));
    ESP_LOGI(TAG,"ready free_internal=%u",unsigned(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
    int skip=0;bool extra=false;
    while(true){
        size_t count=0;
        ESP_ERROR_CHECK(i2s_channel_read(rx,samples,sizeof samples,&count,portMAX_DELAY));
        for(size_t i=0;i<count/sizeof(int32_t);++i) {
            if(front.push(int16_t(samples[i]>>16)) && skip--==0) {
                if(!predict(runner,false)){ESP_LOGE(TAG,"invoke failed");return;}
                skip=extra?12:11;extra=!extra;
            }
        }
    }
}
