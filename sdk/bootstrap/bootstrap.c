/*
 * tw2de (2026-12-30, from fnxf_xiii_lr): the bootstrapper. The NRO on the card is this small program; the real one lies packed in its romfs (nro_pack.h) beside the
 * game's own romfs files. It unpacks it to the first 2 MB boundary of the heap and maps it at a random address that is on such a boundary too, so that the
 * kernel can use 2 MB blocks for the code and the data. hbloader maps an NRO at any 4 KB page, for which the program had to copy itself at its start, and
 * the first copy, as large as the program, stayed unused in the heap. Here at most 2 MB are lost.
 *
 * To the program everything is as hbloader leaves it: the same environment block but for the heap's beginning, the same stack, argv (the NRO on the card,
 * whose romfs it mounts as its own), the thread's TLS slots as they were, no service open. An exception comes to hbloader, from there to this
 * program's beginning and from here to the program's.
 *
 * libnx's kernel and file calls only: no C library heap, no stdio, no fsdev, no romfs device. All that is large goes to the heap the program gets.
 */
#include <arm_acle.h>
#include <string.h>
#include <switch.h>

#include "lz4_block.h"
#include "nro_pack.h"

#define BLOCK 0x200000ull
#define PAGE 0x1000ull
#define UP(v, a) (((v) + (a) - 1) & ~((a) - 1))
#define FAIL(n) diagAbortWithResult(MAKERESULT(Module_HomebrewLoader, 100 + (n)))

typedef struct { u32 key, flags; u64 value[2]; } Entry;  // the homebrew ABI's (libnx env.c)
enum { kEndOfList = 0, kOverrideHeap = 3, kEntries = 32 };

u64 g_program = 0;  // its first instruction; not static: the exception's way reads it
/* envSetup writes hbloader's word for it here. It is libnx's applet.c's, which nothing here uses: without this the weak name was address 0. */
u32 __nx_applet_type = AppletType_None;

static Entry g_entries[kEntries];
static u8 g_tls[0x100];
static FsFile g_file;

extern u64 __stack_top;

/* libnx's own functions, of its __libnx_init. */
void envSetup(void *ctx, Handle main_thread, LoaderReturnFn saved_lr);
void newlibSetup(void);  // the thread's own words, which the locks use
void virtmemSetup(void);

void __libnx_init(void *ctx, Handle main_thread, void *saved_lr) {
  memcpy(g_tls, (u8 *)armGetTls() + 0x100, sizeof(g_tls));
  u32 n = 0;
  while (n < kEntries && (g_entries[n] = ((const Entry *)ctx)[n]).key != kEndOfList) ++n;
  envSetup(ctx, main_thread, (LoaderReturnFn)saved_lr);
  if (n == kEntries) FAIL(0);
  newlibSetup();
  virtmemSetup();
}
void exit(int rc) { (void)rc; svcExitProcess(); }  // (libnx's beginning names it; the C library's is not wanted)

/* A fault of the program: on to its own handler (as hbloader does with an NRO's). */
__asm__(".section .text.__libnx_exception_entry, \"ax\", %progbits\n"
        ".global __libnx_exception_entry\n.type __libnx_exception_entry, %function\n.align 2\n"
        "__libnx_exception_entry:\n"
        "adrp x7, g_program\nldr x7, [x7, #:lo12:g_program]\ncbz x7, 1f\nbr x7\n"
        "1: mov w0, #0xf801\nsvc 0x28\n.previous\n");

/* Never back. Should the program return, the process ends. */
void Go(void *entries, u64 program, u64 stack) NX_NORETURN;
__asm__(".section .text.Go, \"ax\", %progbits\n.global Go\n.type Go, %function\n.align 2\n"
        "Go: mov sp, x2\nmov x8, x1\nmov x1, #-1\nadr x30, 1f\nbr x8\n"
        "1: svc 0x7\n.previous\n");

static u32 Crc32(const u8 *p, u32 n) {
  u32 c = ~0u;
  for (; n >= 8; n -= 8, p += 8) {
    u64 v;
    memcpy(&v, p, 8);
    c = __crc32d(c, v);
  }
  while (n--) c = __crc32b(c, *p++);
  return ~c;
}

static void Read(u64 at, void *to, u64 bytes) {
  u64 got = 0;
  if (R_FAILED(fsFileRead(&g_file, at, to, bytes, FsReadOption_None, &got)) || got != bytes) FAIL(4);
}

/* This NRO on the card: the first word of argv, "sdmc:/switch/...", in quotes or not. */
static void OpenSelf(FsFileSystem *card) {
  static char path[FS_MAX_PATH];
  const char *s = envHasArgv() ? (const char *)envGetArgv() : "";
  while (*s == ' ') ++s;
  const char end = *s == '"' ? *s++ : ' ';
  if (strncmp(s, "sdmc:", 5) == 0) s += 5;
  for (u32 n = 0; s[n] && s[n] != end && n + 1 < sizeof(path); ++n) path[n] = s[n];
  if (R_FAILED(fsOpenSdCardFileSystem(card)) || R_FAILED(fsFsOpenFile(card, path, FsOpenMode_Read, &g_file))) FAIL(3);
}

/* Where the packed program lies in this file: the romfs behind the NRO, its list of files by name. 'spare': memory for the list. */
static u64 FindPack(u8 *spare, u64 room) {
  NroHeader self;
  NroAssetHeader assets;
  romfs_header romfs;
  Read(sizeof(NroStart), &self, sizeof(self));
  Read(self.size, &assets, sizeof(assets));
  if (assets.magic != NROASSETHEADER_MAGIC || !assets.romfs.size) FAIL(5);
  const u64 begin = self.size + assets.romfs.offset;
  Read(begin, &romfs, sizeof(romfs));
  if (romfs.fileTableSize > room) FAIL(5);
  Read(begin + romfs.fileTableOff, spare, romfs.fileTableSize);
  const u32 length = sizeof(NRO_PACK_NAME) - 1;
  for (u64 at = 0; at + sizeof(romfs_file) + length <= romfs.fileTableSize;) {
    const romfs_file *const f = (const romfs_file *)(spare + at);
    if (f->nameLen == length && memcmp(f->name, NRO_PACK_NAME, length) == 0) return begin + romfs.fileDataOff + f->dataOff;
    at += sizeof(romfs_file) + UP((u64)f->nameLen, 4ull);
  }
  FAIL(5);
}

/* The program unpacked to 'to', its bss cleared. Its header. The blocks' list and each packed block lie behind it meanwhile. */
static NroHeader Unpack(u8 *to, u64 room) {
  u64 from = FindPack(to, room);
  NroPackHeader h;
  Read(from, &h, sizeof(h));
  from += sizeof(h);
  if (h.magic != NRO_PACK_MAGIC || !h.blocks || !h.block_size || (u64)h.blocks * h.block_size < h.size || (u64)(h.blocks - 1) * h.block_size >= h.size ||
      UP((u64)h.size, 16) + (u64)h.blocks * sizeof(NroPackBlock) + h.block_size > room)
    FAIL(6);
  NroPackBlock *const blocks = (NroPackBlock *)(to + UP((u64)h.size, 16));
  u8 *const packed = (u8 *)(blocks + h.blocks);
  Read(from, blocks, h.blocks * sizeof(*blocks));
  from += h.blocks * sizeof(*blocks);
  for (u32 i = 0; i < h.blocks; ++i) {
    u8 *const out = to + (u64)i * h.block_size;
    const u32 n = i + 1 < h.blocks ? h.block_size : h.size - i * h.block_size;
    if (blocks[i].packed > n) FAIL(6);
    const bool whole = blocks[i].packed == n;
    Read(from, whole ? out : packed, blocks[i].packed);
    from += blocks[i].packed;
    if ((!whole && !Lz4Unpack(packed, blocks[i].packed, out, n)) || Crc32(out, n) != blocks[i].crc) FAIL(7);
  }
  NroHeader nro;
  memcpy(&nro, to + sizeof(NroStart), sizeof(nro));
  const u64 all = UP((u64)nro.size + nro.bss_size, PAGE);
  if (nro.magic != NROHEADER_MAGIC || nro.size != h.size || all > room) FAIL(8);
  for (int i = 0; i < 3; ++i)
    if ((nro.segments[i].file_off | nro.segments[i].size) & (PAGE - 1) || (u64)nro.segments[i].file_off + nro.segments[i].size > nro.size) FAIL(8);
  memset(to + nro.size, 0, all - nro.size);
  return nro;
}

int main(void) {
  const Handle self = envGetOwnProcessHandle();
  if (!envHasHeapOverride() || self == INVALID_HANDLE) FAIL(1);
  const u64 heap = (u64)envGetHeapOverrideAddr(), heap_end = heap + envGetHeapOverrideSize(), at = UP(heap, BLOCK);
  if (at >= heap_end) FAIL(1);
  if (R_FAILED(smInitialize()) || R_FAILED(fsInitialize())) FAIL(2);
  FsFileSystem card;
  OpenSelf(&card);
  const NroHeader nro = Unpack((u8 *)at, heap_end - at);
  fsFileClose(&g_file);
  fsFsClose(&card);
  fsExit();
  smExit();

  const u64 all = UP((u64)nro.size + nro.bss_size, PAGE), data = nro.segments[2].file_off;
  armDCacheFlush((void *)at, nro.segments[0].size);
  virtmemLock();
  const u64 found = (u64)virtmemFindCodeMemory(all + BLOCK, 0), to = UP(found, BLOCK);
  if (!found || R_FAILED(svcMapProcessCodeMemory(self, to, at, all))) FAIL(9);
  virtmemUnlock();
  if (R_FAILED(svcSetProcessMemoryPermission(self, to + nro.segments[0].file_off, nro.segments[0].size, Perm_Rx)) ||
      R_FAILED(svcSetProcessMemoryPermission(self, to + nro.segments[1].file_off, nro.segments[1].size, Perm_R)) ||
      R_FAILED(svcSetProcessMemoryPermission(self, to + data, all - data, Perm_Rw)))
    FAIL(10);

  for (Entry *e = g_entries; e->key != kEndOfList; ++e)
    if (e->key == kOverrideHeap) e->value[0] = at + all, e->value[1] = heap_end - (at + all);
  svcBreak(BreakReason_NotificationOnlyFlag | BreakReason_PostLoadDll, to, all);
  g_program = to;
  memcpy((u8 *)armGetTls() + 0x100, g_tls, sizeof(g_tls));
  Go(g_entries, to, __stack_top);
}
