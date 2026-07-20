/* The EVT's core_riscv.h includes "CH56xSFR.H" (uppercase extension), which fails on
 * case-sensitive filesystems: forward to the real header. Angle brackets skip this file's own
 * directory, so on a case-insensitive filesystem this cannot recurse into itself. */
#ifndef BSP_CH56XSFR_SHIM_H_
#define BSP_CH56XSFR_SHIM_H_
#include <CH56xSFR.h>
#endif
