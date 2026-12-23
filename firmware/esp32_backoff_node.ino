/*
 * DistillNet-Edge: ESP32 Autonomous Backoff Sensor Node Sketch
 *
 * Uses the distilled INT8 StudentNet (`distillnet_model.h`, < 1 KB weights)
 * to locally choose CSMA/CA backoff or deep sleep without coordinator polling.
 */

#include <Arduino.h>
#include "distillnet_model.h"

static float read_local_rssi_dbm(void) { return -74.0f; }
static float read_local_snr_db(void) { return 11.5f; }
static float measure_cca_busy_ratio(void) { return 0.22f; }
static float read_queue_fill_ratio(void) { return 0.30f; }
static float read_recent_retries(void) { return 0.15f; }
static float read_rssi_trend_db(void) { return -0.8f; }
static float read_battery_mv(void) { return 3120.0f; }
static float read_inter_tx_ms(void) { return 200.0f; }

void setup() {
    Serial.begin(115200);
}

void loop() {
    const float features[DISTILLNET_IN_FEATURES] = {
        read_local_rssi_dbm(),
        read_local_snr_db(),
        measure_cca_busy_ratio(),
        read_queue_fill_ratio(),
        read_recent_retries(),
        read_rssi_trend_db(),
        read_battery_mv(),
        read_inter_tx_ms()
    };

    float logits[DISTILLNET_NUM_CLASSES];
    distillnet_action_t action = distillnet_predict_backoff(features, logits);

    if (action == DISTILLNET_TX_IMMEDIATE) {
        /* CSMA BE=2: transmit packet immediately without coordinator polling */
        Serial.println("[TinyML] TX_IMMEDIATE (BE=2)");
    } else if (action == DISTILLNET_BACKOFF_MODERATE) {
        /* CSMA BE=4: short 12 ms backoff before CCA + TX */
        Serial.println("[TinyML] BACKOFF_MODERATE (BE=4)");
        delay(12);
    } else {
        /* CSMA BE=6: severe interference burst detected -> light sleep 90 ms */
        Serial.println("[TinyML] DEFER_DEEP_SLEEP (BE=6, 90 ms)");
        esp_sleep_enable_timer_wakeup(90000ULL);
        esp_light_sleep_start();
    }
    delay(250);
}
