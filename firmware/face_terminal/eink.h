#pragma once
#include <Arduino.h>
#include "protocol.h"

void eink_begin();

// ROW_BYTES per row, 1 = black. both: also write the previous-image RAM
void eink_write_rows(uint16_t first_row, uint8_t count, const uint8_t* rows, bool both = false);

// blocks until BUSY is idle (inputs still polled)
// false = the panel hung and was reset: resend the whole screen
bool eink_refresh(bool full);
bool eink_clear(); // hardware reset, then white
bool eink_busy_seen(); // did BUSY rise during the last refresh?
uint8_t eink_busy(); // 1 = panel working
