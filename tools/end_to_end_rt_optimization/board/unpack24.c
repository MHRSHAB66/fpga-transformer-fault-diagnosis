/* Packed signed 24-bit little endian -> int32 (sign-extended), exact. Built on the board:
 *   gcc -O2 -shared -fPIC -o libunpack24.so unpack24.c                                    */
#include <stdint.h>

void unpack24(const uint8_t *src, int32_t *dst, int n)
{
    for (int i = 0; i < n; ++i, src += 3) {
        uint32_t u = (uint32_t)src[0] | ((uint32_t)src[1] << 8) | ((uint32_t)src[2] << 16);
        dst[i] = (int32_t)(u << 8) >> 8;
    }
}
