#pragma once
#include "app.h"

void io_begin();
// reports BTN / ENC packets for anything changed
void io_poll(InputHandler report);
