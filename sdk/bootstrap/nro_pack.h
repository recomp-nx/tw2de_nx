// tw2de (2026-12-30, from fnxf_xiii_lr): the packed program in the bootstrapper's romfs (romfs:/program.npk): this header, the blocks' entries, the blocks.
#pragma once
#include <stdint.h>

#define NRO_PACK_NAME "program.npk"
#define NRO_PACK_MAGIC 0x314B504Eu  // "NPK1"

typedef struct {
  uint32_t magic;
  uint32_t size;        // the program's NRO (without icon, name and romfs: those are the bootstrapper's)
  uint32_t block_size;  // of the program a block holds (the last one the rest)
  uint32_t blocks;
} NroPackHeader;

typedef struct {
  uint32_t packed;  // its bytes in the file; as many as it holds: not packed
  uint32_t crc;     // CRC-32 of what it holds
} NroPackBlock;
