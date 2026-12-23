/*
 * DistillNet-Edge: ARM Cortex-M0+ Standalone Backoff Inference Example
 *
 * Zero dynamic allocation (< 256 B stack SRAM), C99 standard library free
 * during inference, suitable for bare-metal or FreeRTOS Cortex-M0+ nodes.
 */

#include <stdio.h>
#include "distillnet_model.h"

int main(void) {
    /* Example telemetry under strong co-channel interference */
    const float noisy_slot[DISTILLNET_IN_FEATURES] = {
        -82.0f,  /* rssi_dbm */
        -4.5f,   /* snr_db */
        0.72f,   /* cca_busy_ratio */
        0.25f,   /* queue_fill_ratio */
        1.40f,   /* recent_retries */
        -3.5f,   /* rssi_trend_db */
        3050.0f, /* battery_mv */
        180.0f   /* inter_tx_ms */
    };

    float logits[DISTILLNET_NUM_CLASSES];
    distillnet_action_t action = distillnet_predict_backoff(noisy_slot, logits);
    printf("Action=%d logits=[%.3f, %.3f, %.3f]\n",
           (int)action, logits[0], logits[1], logits[2]);
    return 0;
}
