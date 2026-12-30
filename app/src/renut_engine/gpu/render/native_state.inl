// tw2de (2026-12-28; from fnxf_xiii_lr of 2026-12-27 and mf2_nx of 2026-12-26): included by draw.cpp before DrawStateLocked. The state object of a native draw: what the
// whole way made of the state the game set, by the name that state's own values give it (NativeNameOf: shaders, declaration, render
// states, textures and their samplers, targets, viewport). A later draw of the same name needs only its mesh and its constants, whichever draws
// came between (backend/queued.cpp).
// tw2de_native_state_verify: every draw goes the whole way, and what it made is compared with the object of its name, by its parts, with
// whether the object's own test says the part still holds.
#if defined(PLUME_DEKO3D)
namespace {
// A few words the same (memcmp is a call for these sizes).
template <size_t kWords>
inline bool SameWords(const void *a, const void *b) {
  static_assert(kWords % 2 == 0);
  uint64_t d = 0;
  for (size_t i = 0; i < kWords / 2; ++i) {
    uint64_t x, y;
    std::memcpy(&x, static_cast<const u8 *>(a) + 8 * i, 8);
    std::memcpy(&y, static_cast<const u8 *>(b) + 8 * i, 8);
    d |= x ^ y;
  }
  return d == 0;
}

// The targets a pass draws into, shared by all the objects that draw into them: looked up again once when any target was made,
// retired or sized, or the picture's scale changed. `version`: another one when something of it is another.
struct NativeTargets {
  u32 desc[d3d::kMaxRenderTargets + 1][4] = {};
  Targets targets;
  uint64_t surface_epoch = 0, framebuffer_epoch = 0, version = 0;
  u32 tiles = 0, predication = 0;
  float drs = 0.0f, factor = 0.0f, step = 0.0f;
  bool ok = false, phase = false;  // phase: of the output phase (NativeOutputPhase)
};
std::vector<std::unique_ptr<NativeTargets>> g_native_targets;  // a few (each pass's)

constexpr u32 kNullLines = 1u << 2 | 1u << 4;  // (NativeState::null_lines)
struct alignas(64) NativeState {
  // Looked at by every draw of it (kept together: a frame's draws go over some 1,000 objects, all out of the cache).
  const ShaderRecord *vs = nullptr, *ps_found = nullptr, *ps = nullptr;
  const VertexDeclarationRecord *declaration = nullptr;
  bool vertex_textures = false;
  plume::RenderPipeline *pipeline = nullptr;
  NativeTargets *set = nullptr;  // the targets' shared record, and the version of it this object was found right with
  uint64_t set_version = 0;
  uint64_t texture_frame = 0, texture_epoch = 0, depth_epoch = 0;
  uint64_t prebuild_epoch = 0;
  const u32 *vs_used = nullptr, *ps_used = nullptr;
  uint64_t rest = 0;  // the shared constants after the texture words, but for the mesh's word: their hash
  u32 line_ids[14] = {};  // and a number for what each 64-byte line of them is (NativeLineId); 0: the mesh's word's
  // The sampled textures but `other_slots` are plain ones (PlainListed), found right in this generation: right while it is the same, looked at
  // again all the same from plain_until on (their last use is noted then).
  u32 other_slots = 0;
  uint64_t plain_generation = 0, plain_until = 0;
  u32 null_lines = 0;  // the lines of the texture words with no 3D or cube texture (2, 4), a bit each
  u32 texture_mask = 0;
  u32 look = ~0u;
  int ab_off = 0;
  u32 color_count = 0;  // the colour targets it writes
  bool scene_colour = false;  // a colour target that is no shadow map's (NoteOverlayResolutionsLocked)
  bool depth_readonly = false, depth_stencil_only = false;  // it cannot change the depth; writes the stencil at most (tw2de_depth_handover_readonly)
  int8_t exporting = -1;  // a shader of it writes memory (-1: not looked at)
  bool drs_note = false, drs_geometry = false, marks_scene = false;
  bool depth_counts = false, stencil_used = false;
  bool effects = true;  // a texture of it has to be bound again at every draw (its layout can have changed)
  bool blends_constant = false, biased = false;  // render states set by a command of their own, not in the key
  float blend_constant[4] = {}, bias[2] = {};     // (the blend factor; the depth bias and its slope)
  bool kind[4] = {};
  // The sampled slots that have a texture: each one's entry in the textures' memo, and what it was when the words were taken.
  struct Slot {
    TextureSlotMemo *memo;
    uint64_t serial, key;
  };
  Slot slots[8] = {};  // (more of them: looked up in `more`)
  Slot more[24] = {};
  Slot &At(u32 i) { return i < 8 ? slots[i] : more[i - 8]; }
  HostSurface *colors[d3d::kMaxRenderTargets] = {};
  Targets targets;
  ViewportState viewport;
  SharedConstants sc;
  PipelineKey key{};
  BindEffects fx[32];
  FetchFilterOverrides filters;
  // For the check alone (tw2de_native_state_verify).
  uint64_t surface_epoch = 0, framebuffer_epoch = 0;
  u32 tiles = 0, predication = 0;
  float drs = 0.0f;
  u32 surface_va[d3d::kMaxRenderTargets + 1] = {};
  u32 surface_desc[d3d::kMaxRenderTargets + 1][4] = {};
  u32 texture_header[32][6] = {};
};
std::unordered_map<uint64_t, std::unique_ptr<NativeState>> g_native_states;
// The same by name in one step (an entry of the map's looked up last with these bits).
struct NativeFind {
  uint64_t name;
  NativeState *state;
};
NativeFind g_native_find[8192];
inline NativeState *FindNativeState(uint64_t name) {
  NativeFind &f = g_native_find[(name >> 20) & 8191u];
  if (f.name == name)
    return f.state;
  const auto it = g_native_states.find(name);
  if (it == g_native_states.end() || !it->second)
    return nullptr;
  f = {name, it->second.get()};
  return f.state;
}
// A state by its name without its textures: any object with it. All of an object but its texture words comes from the rest (the key, the
// targets, the viewport, the constants after them): one with other textures is made from it, not the whole way.
std::unordered_map<uint64_t, NativeState *> g_native_bases;
NativeState *DeriveNativeState(uint64_t name, uint64_t base, const NativeState *from = nullptr) {
  if (!from) {
    const auto it = g_native_bases.find(base);
    from = it == g_native_bases.end() ? nullptr : it->second;
  }
  if (!base || !from || g_native_states.size() > 16384)
    return nullptr;
  std::unique_ptr<NativeState> &slot = g_native_states[name];
  if (!slot)
    slot = std::make_unique<NativeState>(*from);
  NativeState &o = *slot;
  std::fill(std::begin(o.slots), std::end(o.slots), NativeState::Slot{});
  std::fill(std::begin(o.more), std::end(o.more), NativeState::Slot{});
  std::fill(std::begin(o.fx), std::end(o.fx), BindEffects{});
  for (u32 r = 0; r < 32; ++r) {
    o.sc.texture_indices[0][r] = kNullTextureSlot;
    o.sc.texture_indices[1][r] = kNullTexture3DSlot;
    o.sc.texture_indices[2][r] = kNullTextureCubeSlot;
    o.sc.sampler_indices[r] = SamplerWord(kLinearClampSamplerSlot);
  }
  o.texture_frame = o.texture_epoch = o.depth_epoch = ~uint64_t(0);  // filled by its first draw
  o.null_lines = kNullLines;
  o.plain_generation = 0;
  o.look = ~0u;
  return FindNativeState(name);
}
// The lines of the shared constants after the texture words (0-7) without the one that has the mesh's word.
constexpr u32 kMeshWordLine = u32((offsetof(SharedConstants, tessellation) + 3 * sizeof(SharedConstants::tessellation[0])) / 64);
constexpr u32 kRestLines = (((1u << ((sizeof(SharedConstants) + 63) / 64)) - 1u) & ~kTextureLines) & ~(1u << kMeshWordLine);

struct NativeStateStats {
  enum Part : u32 { kShaders, kTargets, kViewport, kTextures, kConstants, kBools, kKey, kPipeline, kParts };
  uint64_t draws = 0, unnamed = 0, left = 0, fresh = 0, compared = 0;
  uint64_t held[kParts] = {}, equal[kParts] = {}, wrong[kParts] = {};  // the test passed; the part is the same; passed but not
  uint64_t all_held = 0, all_equal = 0;
  uint64_t based = 0, based_wrong[6] = {};  // compared with another object of the same base; what of it was not this draw's
  uint64_t why[5] = {};  // of the textures not held: another frame, texture epoch, depth epoch, header; the surfaces' epoch
};
NativeStateStats g_native_stats;
constexpr const char *kNativeParts[NativeStateStats::kParts] = {"shaders",   "targets", "viewport", "textures",
                                                                "constants", "bools",   "key",      "pipeline"};

bool NativeStateVerifyOn() {
  static std::atomic<int8_t> once{-1};
  return tw2de::OnceFlag(once, [] { return bool(REXCVAR_GET(tw2de_native_state_verify)); });
}

void NativeStateReport() {
  NativeStateStats &st = g_native_stats;
  std::string t;
  const double n = double(std::max<uint64_t>(st.compared, 1));
  for (u32 p = 0; p < NativeStateStats::kParts; ++p)
    t += fmt::format(" {} {:.1f}/{:.1f}/{}", kNativeParts[p], 100.0 * double(st.held[p]) / n, 100.0 * double(st.equal[p]) / n,
                     st.wrong[p]);
  RGPU_INFO("[native object] {} draws the whole way ({} without a name, {} no native draw can be), {} objects ({} made now), {} "
            "compared: all parts hold {:.1f}%, are the same {:.1f}%; each part, % its test says it holds / % the same / "
            "held but not the same:{}; of the compared, another texture frame {:.1f}%, texture epoch {:.1f}%, depth epoch "
            "{:.1f}%, header {:.1f}%, surface epoch {:.1f}%",
            st.draws, st.unnamed, st.left, g_native_states.size(), st.fresh, st.compared, 100.0 * double(st.all_held) / n,
            100.0 * double(st.all_equal) / n, t, 100.0 * double(st.why[0]) / n, 100.0 * double(st.why[1]) / n,
            100.0 * double(st.why[2]) / n, 100.0 * double(st.why[3]) / n, 100.0 * double(st.why[4]) / n);
  RGPU_INFO("[native object] {} compared with another of the same state and other textures; not the same: shaders {}, targets {}, key "
            "{}, constants {}, slots and depth {}, viewport {}", st.based, st.based_wrong[0], st.based_wrong[1], st.based_wrong[2],
            st.based_wrong[3], st.based_wrong[4], st.based_wrong[5]);
  st = {};
}

// The parts that say when an object was made or last found right.
void NativeStateStamp(NativeState &o) {
  o.surface_epoch = SurfaceEpochLocked();
  o.framebuffer_epoch = FramebufferEpochLocked();
  o.tiles = u32(g_tiles.size());
  o.predication = g_replay_predication;
  o.drs = g_drs_factor;
  std::memcpy(o.surface_va, g_targets_reuse.va, sizeof(o.surface_va));
  std::memcpy(o.surface_desc, g_targets_reuse.desc, sizeof(o.surface_desc));
}
void NativeStateStampTextures(const GuestDevice &device, NativeState &o) {
  o.texture_frame = TextureFrameLocked();
  o.texture_epoch = g_texture_epoch;
  o.depth_epoch = g_depth_epoch;
  for (u32 left = o.texture_mask; left; left &= left - 1) {
    const u32 r = u32(std::countr_zero(left));
    if (r >= d3d::kTextureFetchSlots)
      break;
    const u32 va = device.Texture(r);
    if (const auto *header = va ? GuestPtr<const d3d::BaseTexture>(va) : nullptr)
      std::memcpy(o.texture_header[r], &header->Format, sizeof(o.texture_header[r]));
  }
}

// The shared constants after the texture words, but for the mesh's own word: their hash.
uint64_t NativeRestOf(SharedConstants &sc) {
  const u32 word = sc.tessellation[3];
  sc.tessellation[3] = 0;
  const uint64_t rest = XXH3_64bits(reinterpret_cast<const u8 *>(&sc) + 512, sizeof(sc) - 512) | 1u;
  sc.tessellation[3] = word;
  return rest;
}

// The same content, the same number, for the lines 8 to 21 of the shared constants (never 0; exact: compared, not only hashed).
constexpr u32 kRestFirstLine = 8;
static_assert((sizeof(SharedConstants) + 63) / 64 == kRestFirstLine + 14);
u32 NativeLineId(const u8 *line, u32 bytes) {
  struct Line {
    u8 bytes[64];
    u32 next;
  };
  static std::vector<Line> lines;
  static std::unordered_map<uint64_t, u32> first;
  Line now{};
  std::memcpy(now.bytes, line, bytes);
  u32 &head = first[XXH3_64bits(now.bytes, 64)];
  for (u32 id = head; id; id = lines[id - 1].next)
    if (std::memcmp(lines[id - 1].bytes, now.bytes, 64) == 0)
      return id;
  now.next = head;
  lines.push_back(now);
  return head = u32(lines.size());
}
void NativeLinesOf(NativeState &o) {
  for (u32 i = 0; i < 14; ++i) {
    const u32 line = kRestFirstLine + i, at = line * 64;
    o.line_ids[i] = line == kMeshWordLine ? 0 : NativeLineId(reinterpret_cast<const u8 *>(&o.sc) + at, std::min<u32>(64, u32(sizeof(o.sc)) - at));
  }
}
// The lines of the texture words a draw of it does not read: fetch constants 16 to 31.
inline u32 NativeUnreadLines(const NativeState &o) { return o.texture_mask >> 16 ? 0u : 0xAAu; }

// The end of a draw that went the whole way; `plain`: one the mesh repeat could follow (its conditions).
void NativeStateNote(uint64_t name, uint64_t base, bool plain, const GuestDevice &device, NativeState &now) {
  NativeStateStats &st = g_native_stats;
  if ((++st.draws & 0x7FFF) == 0 && NativeStateVerifyOn())
    NativeStateReport();
  if (!name || !plain) {
    ++(name ? st.left : st.unnamed);
    return;
  }
  NativeStateStamp(now);
  NativeStateStampTextures(device, now);
  now.prebuild_epoch = PrebuildEpochLocked();
  now.rest = NativeRestOf(now.sc);
  NativeLinesOf(now);
  now.null_lines = kNullLines;
  for (u32 r = 0; r < 16; ++r)
    now.null_lines &= (now.sc.texture_indices[1][r] == kNullTexture3DSlot ? ~0u : ~4u) & (now.sc.texture_indices[2][r] == kNullTextureCubeSlot ? ~0u : ~16u);
  now.ab_off = tw2de::renut_gpu::g_ab_off.load(std::memory_order_relaxed);
  if (g_native_states.size() > 16384) {  // (the draw made last is not a native one here: its object is not used again)
    g_native_states.clear();
    g_native_bases.clear();
    std::memset(g_native_find, 0, sizeof(g_native_find));
  }
  std::unique_ptr<NativeState> &slot = g_native_states[name];
  const bool fresh = !slot;
  if (fresh)
    slot = std::make_unique<NativeState>(now);
  // The check of what DeriveNativeState takes from another object with this base: all but the texture words has to be this draw's.
  if (const auto it = g_native_bases.find(base); NativeStateVerifyOn() && base && it != g_native_bases.end() && it->second != slot.get()) {
    const NativeState &b = *it->second;
    if (b.surface_epoch == now.surface_epoch && b.framebuffer_epoch == now.framebuffer_epoch && b.tiles == now.tiles && b.drs == now.drs &&
        b.predication == now.predication && b.ab_off == now.ab_off && std::memcmp(b.surface_desc, now.surface_desc, sizeof(b.surface_desc)) == 0) {
      const u32 differs = u32(b.vs != now.vs || b.ps != now.ps || b.ps_found != now.ps_found || b.declaration != now.declaration) |
                          u32(!SameTargets(b.targets, now.targets)) << 1 | u32(std::memcmp(&b.key, &now.key, sizeof(b.key)) != 0) << 2 |
                          u32(b.rest != now.rest && std::memcmp(b.sc.booleans, now.sc.booleans, sizeof(b.sc.booleans)) == 0) << 3 |
                          u32(b.texture_mask != now.texture_mask ||
                              b.depth_counts != now.depth_counts || b.color_count != now.color_count) << 4 |
                          u32(std::memcmp(&b.viewport.viewport, &now.viewport.viewport, sizeof(b.viewport.viewport)) != 0 ||
                              std::memcmp(&b.viewport.scissor, &now.viewport.scissor, sizeof(b.viewport.scissor)) != 0) << 5;
      ++st.based;
      for (u32 i = 0; i < 6; ++i)
        st.based_wrong[i] += (differs >> i) & 1u;
    }
  }
  if (base)
    g_native_bases[base] = slot.get();  // the one made last: it is as things are now
  if (fresh) {
    ++st.fresh;
    return;
  }
  if (!NativeStateVerifyOn()) {
    *slot = now;
    return;
  }
  const NativeState &o = *slot;
  ++st.compared;
  using S = NativeStateStats;
  bool held[S::kParts], equal[S::kParts];
  const bool surfaces = o.surface_epoch == now.surface_epoch && o.framebuffer_epoch == now.framebuffer_epoch &&
                        std::memcmp(o.surface_desc, now.surface_desc, sizeof(o.surface_desc)) == 0;
  const bool frame = o.texture_frame == now.texture_frame, epoch = o.texture_epoch == now.texture_epoch;
  const bool depth = o.depth_epoch == now.depth_epoch;
  const bool header = std::memcmp(o.texture_header, now.texture_header, sizeof(o.texture_header)) == 0;
  st.why[0] += !frame, st.why[1] += !epoch, st.why[2] += !depth, st.why[3] += !header, st.why[4] += !surfaces;
  held[S::kShaders] = true;
  held[S::kTargets] = surfaces;
  held[S::kViewport] = surfaces && o.drs == now.drs && o.tiles == now.tiles && o.predication == now.predication;
  held[S::kTextures] = frame && epoch && depth && header;
  held[S::kConstants] = held[S::kViewport];
  held[S::kBools] = true;
  held[S::kKey] = surfaces && o.ab_off == now.ab_off;
  held[S::kPipeline] = held[S::kKey] && o.prebuild_epoch == now.prebuild_epoch;
  equal[S::kShaders] = o.vs == now.vs && o.ps == now.ps && o.ps_found == now.ps_found && o.declaration == now.declaration;
  equal[S::kTargets] = SameTargets(o.targets, now.targets);
  equal[S::kViewport] = std::memcmp(&o.viewport.viewport, &now.viewport.viewport, sizeof(o.viewport.viewport)) == 0 &&
                        std::memcmp(&o.viewport.scissor, &now.viewport.scissor, sizeof(o.viewport.scissor)) == 0;
  constexpr size_t kBools = offsetof(SharedConstants, booleans), kRest = offsetof(SharedConstants, screen_offset);
  equal[S::kTextures] = std::memcmp(&o.sc, &now.sc, kBools) == 0;
  equal[S::kBools] = std::memcmp(o.sc.booleans, now.sc.booleans, sizeof(o.sc.booleans)) == 0;
  now.sc.tessellation[3] = o.sc.tessellation[3];  // the mesh's own word
  equal[S::kConstants] = std::memcmp(reinterpret_cast<const u8 *>(&o.sc) + kRest, reinterpret_cast<const u8 *>(&now.sc) + kRest,
                                     sizeof(o.sc) - kRest) == 0;
  equal[S::kKey] = std::memcmp(&o.key, &now.key, sizeof(o.key)) == 0;
  equal[S::kPipeline] = o.pipeline == now.pipeline;
  bool all_held = true, all_equal = true;
  static u32 logged[S::kParts];
  for (u32 p = 0; p < S::kParts; ++p) {
    st.held[p] += held[p];
    st.equal[p] += equal[p];
    all_held &= held[p];
    all_equal &= equal[p];
    if (held[p] && !equal[p]) {
      ++st.wrong[p];
      if (logged[p]++ < 6)
        RGPU_WARN("[native object] {:016X}: its {} should hold but differ (vs {:016X} ps {:016X}, {} colour targets, dc {:08X} / "
                  "{:08X}, blend {:08X} / {:08X}, mask {:X} / {:X}, bools {:08X} {:08X} / {:08X} {:08X})", name, kNativeParts[p],
                  now.vs->hash, now.ps_found ? now.ps_found->hash : 0, now.targets.color_count, o.key.depth_control,
                  now.key.depth_control, o.key.blend_control[0], now.key.blend_control[0], o.key.color_mask, now.key.color_mask,
                  o.sc.booleans[0], o.sc.booleans[4], now.sc.booleans[0], now.sc.booleans[4]);
    }
  }
  st.all_held += all_held;
  st.all_equal += all_equal;
  *slot = now;
}

struct NativeDrawStats {
  uint64_t draws = 0, drawn = 0, repeated = 0, dropped = 0, whole = 0, fresh_targets = 0, fresh_textures = 0, fresh_pipeline = 0, derived = 0,
           siblings = 0, prepared = 0, taken_over = 0, follows = 0, same_name = 0, same_words = 0, fresh_why[5] = {};
  uint64_t refused[20] = {};
};
NativeDrawStats g_native_draws;
void NativeDrawReport() {
  NativeDrawStats &st = g_native_draws;
  if ((++st.draws & 0x3FFFF) != 0)
    return;
  if (REXCVAR_GET(log_native_draws)) {
    RGPU_INFO("[native draw] {:.1f}% with the name of the draw before or its textures' changed slots alone ({:.1f}%), its words not looked at", 100.0 * double(st.same_name) / double(st.draws), 100.0 * double(st.same_words) / double(st.draws));
    std::string t;
    for (u32 i = 1; i < 20; ++i)
      if (st.refused[i])
        t += fmt::format(" {}:{:.1f}%", i, 100.0 * double(st.refused[i]) / double(st.draws));
    RGPU_INFO("[native draw] {} draws: {:.1f}% from their object ({:.1f}% that of the draw before; {:.1f}% with another set of targets than before; {:.2f} texture slots a draw looked up again, "
              "{} pipelines, {} objects made from another with other textures), {} dropped, {} objects of {} states; not (1 no name, 2 no object, 3 the call, 4 modes, 5 the picture's end, 6 "
              "exports, carries or levels pending, 7 the list, 8 shaders or declaration, 9 bools, 10 targets, 11 a handed "
              "target, 12 viewport, 13 memexport, 14 the scene's first draw, 15 no pipeline, 17 reads the scene's resolve before its upscale):{}",
              st.draws, 100.0 * double(st.drawn) / double(st.draws), 100.0 * double(st.repeated) / double(st.draws), 100.0 * double(st.fresh_targets) / double(st.draws),
              double(st.fresh_textures) / double(st.draws), st.fresh_pipeline, st.derived, st.dropped, g_native_states.size(), g_native_bases.size(), t);
    static uint64_t epoch = 0;
    RGPU_INFO("[native draw] of them {:.1f}% with other textures only than the draw before, {:.1f}% with a prepared mesh; slots looked up "
              "again, a draw: new object {:.2f}, entry another's now {:.2f}, first in its frame {:.2f}, texture epoch {:.2f} ({} epochs), "
              "other {:.2f}; taken from another object {:.2f}; right behind a native draw {:.1f}%", 100.0 * double(st.siblings) / double(st.draws), 100.0 * double(st.prepared) / double(st.draws),
              double(st.fresh_why[0]) / double(st.draws), double(st.fresh_why[1]) / double(st.draws), double(st.fresh_why[2]) / double(st.draws),
              double(st.fresh_why[3]) / double(st.draws), g_texture_epoch - epoch, double(st.fresh_why[4]) / double(st.draws), double(st.taken_over) / double(st.draws),
              100.0 * double(st.follows) / double(st.draws));
    epoch = g_texture_epoch;
    const PlainStats &p = g_plain_stats;
    RGPU_INFO("[native draw] plain textures: {} renewed without a bind ({:.2f} a draw); not: a new resolve destination {}, another host texture {}, "
              "another header {}, written {}; never plain: targets and resolves {}, no hash {}, linear {}, exports {}, over a resolve {}", p.renewed,
              double(p.renewed) / double(st.draws), p.epoch, p.other, p.header, p.written, p.not_plain[1], p.not_plain[2], p.not_plain[3],
              p.not_plain[4], p.not_plain[5]);
    g_plain_stats = {};
    const PlainSweepStats &w = g_plain_sweep_stats;
    const double wn = double(std::max<uint64_t>(w.frames, 1));
    RGPU_INFO("[native draw] plain textures a frame: {:.0f} looked at together, {:.2f} of them changed; states that then looked at none of theirs "
              "{:.0f}, at the others only {:.0f}, at all {:.0f}; generation {}", double(w.textures) / wn, double(w.changed) / wn, double(w.same) / wn,
              double(w.part) / wn, double(w.whole) / wn, g_plain_generation);
    g_plain_sweep_stats = {};
  }
  st = {};
}

// A sampled texture's bind done again (its transitions and counters).
inline void NativeTextureUse(const BindEffects &fx) {
  for (HostTexture *tex : fx.transition)
    if (tex)
      TransitionTextureLocked(tex, plume::RenderTextureLayout::SHADER_READ);
  if (fx.handover_surface)
    TransitionSurfaceLocked(fx.handover_surface, plume::RenderTextureLayout::SHADER_READ);
  if (fx.handover_image)
    TransitionDepthImageLocked(*fx.handover_image, plume::RenderTextureLayout::SHADER_READ);
  if (fx.float_sampled)
    tw2de::renut_gpu::CountDepthFloatSampled();
  if (fx.words_viewed)
    tw2de::renut_gpu::CountDepthWords(true);
}

// By what the surfaces are (as the states' names, and as GetHostSurfaceLocked's key): where they are changes with every pass.
// tw2de (2026-12-29): the output phase (with dynamic resolution or a 1080p output: after the picture's copy, the interface drawn at the output's size).
// The same surfaces are other images in it: a draw's name and its targets' record are kept apart for it.
inline bool NativeOutputPhase() { return g_output_copied_frame == TextureFrameLocked(); }
// A target the whole way would promote to the output's size at this draw (DrawStateLocked: once; from then on it is the output's).
inline bool NativePromotes(const Targets &t) {
  if (!OutputPromotionOn())
    return false;
  const auto would = [](const HostSurface *s) {
    return s && !((s->info_word >> 16) & 3) && ScenesVariant(s) && SceneSized(d3d::SurfaceWidth(s->size_word), d3d::SurfaceHeight(s->size_word));
  };
  bool any = would(t.depth);
  for (u32 i = 0; i < t.color_count; ++i)
    any |= would(t.colors[i]);
  return any;
}
NativeTargets *NativeTargetsFor(const GuestDevice &device) {
  const bool phase = NativeOutputPhase();
  u32 desc[d3d::kMaxRenderTargets + 1][4];
  for (u32 i = 0; i <= d3d::kMaxRenderTargets; ++i)
    SurfaceDescWords(device.Target(i), desc[i]);
  for (const auto &s : g_native_targets)
    if (s->phase == phase && std::memcmp(s->desc, desc, sizeof(desc)) == 0)
      return s.get();
  g_native_targets.push_back(std::make_unique<NativeTargets>());
  std::memcpy(g_native_targets.back()->desc, desc, sizeof(desc));
  g_native_targets.back()->phase = phase;
  return g_native_targets.back().get();
}
bool NativeTargetsHold(const NativeTargets &s) {
  return s.ok && s.surface_epoch == SurfaceEpochLocked() && s.framebuffer_epoch == FramebufferEpochLocked() && s.drs == g_drs_factor &&
         s.tiles == g_tiles.size() && s.predication == g_replay_predication;
}
// The device has these targets set (the draw's name says so).
bool NativeTargetsRenew(NativeTargets &s, const GuestDevice &device) {
  static uint64_t versions = 0;
  Targets made;
  if (!GatherTargets(device, made)) {
    s.ok = false;
    return false;
  }
  const float factor = made.scale.DrawFactor(), step = DrsStep();
  if (!s.ok || !SameTargets(made, s.targets) || s.drs != g_drs_factor || s.tiles != g_tiles.size() ||
      s.predication != g_replay_predication || s.factor != factor || s.step != step)
    s.version = ++versions;
  s.targets = made;
  s.factor = factor;
  s.step = step;
  s.surface_epoch = SurfaceEpochLocked();
  s.framebuffer_epoch = FramebufferEpochLocked();
  s.tiles = u32(g_tiles.size());
  s.predication = g_replay_predication;
  s.drs = g_drs_factor;
  s.ok = true;
  return true;
}

// The native draw made last: while nothing else has run since (the item's number the next one) and the name is the same, all
// its state is still bound.
struct NativeLast {
  uint64_t layouts = 0;  // g_layout_changes after it
  uint64_t name = 0, base = 0, serial = 0, generation = 0, frame = 0;  // generation: g_bound's
  uint64_t pushes = 0, rest = 0;  // the shared constants pushed by it: how many pushes then, their NativeState::rest
  u32 line_ids[14] = {};          // and line_ids
  u32 null_lines = 0;             // and null_lines
  NativeState *state = nullptr;
  const NativeTargets *set = nullptr;  // the targets bound, and how
  uint64_t set_version = 0;
  bool effects = false, depth_readonly = false, depth_writes = false;
  u8 bools[32] = {};
};
NativeLast g_native_last;

// The float constants of a native draw: those its shaders read that the buffers do not hold.
void NativeFloats(plume::RenderCommandList *cmd, NativeState &o, const u8 *device_state, const ReplayConstants &constants) {
  const ShaderCacheEntry *const vs = o.vs->entry, *const ps = o.ps ? o.ps->entry : nullptr;
  if (!FloatsHeld(g_bound.pushed_vs, o.vs_used, vs, constants.replay, constants.vs_dirty))
    PushFloatConstants(cmd, DrawFloatConstants(device_state, &constants, false), o.vs_used, g_bound.pushed_vs, vs, g_pushed_buffers.address);
  if (!FloatsHeld(g_bound.pushed_ps, o.ps_used, ps, constants.replay, constants.ps_dirty))
    PushFloatConstants(cmd, DrawFloatConstants(device_state, &constants, true), o.ps_used, g_bound.pushed_ps, ps,
                       g_pushed_buffers.address + kPushedFloatStride);
  g_bound.vs_constants.replay = 0;
  g_bound.ps_constants.replay = 0;
}

// Diagnostic (tw2de_native_draw_check, off): a native draw's texture words against those made anew from the D3DDevice (told of them first),
// and every float register its shaders read against the D3DDevice's.
struct NativeCheck {
  uint64_t draws = 0, textures = 0, textures_wrong = 0, registers = 0, registers_wrong = 0;
};
NativeCheck g_native_check;
bool NativeCheckOn() {
  static std::atomic<int8_t> once{-1};
  return tw2de::OnceFlag(once, [] { return bool(REXCVAR_GET(tw2de_native_draw_check)); });
}
void NativeCheckDraw(const NativeState &o, const GuestDevice &device, const u8 *device_state, const DrawCall &call) {
  NativeCheck &n = g_native_check;
  {
    g_handover_targets = &o.targets;
    g_draw_depth_readonly = o.depth_readonly;
    g_mag_linear = o.targets.color_count && o.targets.colors[0] && o.targets.colors[0]->scale.code != 0 && !o.targets.colors[0]->scale.Dynamic();
    static SharedConstants made;
    for (u32 left = o.texture_mask & 0xFFFFFu; left; left &= left - 1) {
      const u32 r = u32(std::countr_zero(left));
      if (!device.Texture(r))
        continue;
      made.texture_indices[0][r] = kNullTextureSlot;
      made.texture_indices[1][r] = kNullTexture3DSlot;
      made.texture_indices[2][r] = kNullTextureCubeSlot;
      BindEffects fx[32];
      FillTextureSlot(device, r, made, fx, nullptr, o.filters.Empty() ? nullptr : &o.filters);
      ++n.textures;
      if (o.vs->entry && (o.vs->entry->textureFetchMask >> r & 1u) && made.texture_indices[0][r] != kNullTextureSlot)
        made.texture_indices[1][r] = made.texture_indices[0][r];
      if (made.texture_indices[0][r] != o.sc.texture_indices[0][r] || made.texture_indices[1][r] != o.sc.texture_indices[1][r] ||
          made.texture_indices[2][r] != o.sc.texture_indices[2][r] || made.sampler_indices[r] != o.sc.sampler_indices[r]) {
        if (n.textures_wrong++ < 24)
          RGPU_WARN("[native check] texture slot {}: {:08X} / {:08X} / {:08X} sampler {:08X}, from the D3DDevice {:08X} / {:08X} / {:08X} sampler "
                    "{:08X} (texture {:08X}; vs {:016X} ps {:016X})", r, o.sc.texture_indices[0][r], o.sc.texture_indices[1][r],
                    o.sc.texture_indices[2][r], o.sc.sampler_indices[r], made.texture_indices[0][r], made.texture_indices[1][r],
                    made.texture_indices[2][r], made.sampler_indices[r], device.Texture(r), o.vs->hash, o.ps ? o.ps->hash : 0);
      }
    }
    g_handover_targets = nullptr;
    g_draw_depth_readonly = false;
  }
  constexpr u32 kAt[2] = {u32(offsetof(d3d::Device, m_Constants) + offsetof(d3d::Constants, VertexShaderF)),
                          u32(offsetof(d3d::Device, m_Constants) + offsetof(d3d::Constants, PixelShaderF))};
  for (u32 k = 0; k < 2; ++k) {
    const ConstantUpload &last = k ? g_bound.pushed_ps : g_bound.pushed_vs;
    const ShaderRecord *shader = k ? o.ps : o.vs;
    const u32 *used = k ? o.ps_used : o.vs_used;
    if (!shader || !used)
      continue;
    for (u32 r = 0; r < 256; ++r) {
      if (!((used[r / 32] >> (r % 32)) & 1) || ((last.literal_regs[r / 32] >> (r % 32)) & 1))
        continue;
      ++n.registers;
      if (!((last.valid[r / 32] >> (r % 32)) & 1) || std::memcmp(last.bytes + r * 16, device_state + kAt[k] + r * 16, 16) != 0)
        if (n.registers_wrong++ < 24)
          RGPU_WARN("[native check] {} register {} is not the D3DDevice's (held {}; vs {:016X} ps {:016X})", k ? "pixel" : "vertex", r,
                    (last.valid[r / 32] >> (r % 32)) & 1, o.vs->hash, o.ps ? o.ps->hash : 0);
    }
  }
  if ((++n.draws & 0x3FFFF) == 0)
    RGPU_INFO("[native check] {} draws: {} texture slots, {} wrong; {} registers, {} wrong", n.draws, n.textures, n.textures_wrong, n.registers,
              n.registers_wrong);
}

// The same for the shared constants: what the buffer holds after the push against the object's, all but the texture words it does not read.
void NativeCheckShared(const NativeState &o) {
  static uint64_t draws = 0, wrong = 0;
  const auto *now = reinterpret_cast<const u8 *>(&o.sc), *held = reinterpret_cast<const u8 *>(&g_bound.pushed_shared);
  for (u32 line = 0; line * 64 < sizeof(o.sc); ++line)
    if (!((NativeUnreadLines(o) >> line) & 1) && std::memcmp(now + line * 64, held + line * 64, std::min<size_t>(64, sizeof(o.sc) - line * 64)) != 0)
      if (wrong++ < 24)
        RGPU_WARN("[native check] line {} of the shared constants is not the draw's (vs {:016X} ps {:016X})", line, o.vs->hash, o.ps ? o.ps->hash : 0);
  if ((++draws & 0x3FFFF) == 0)
    RGPU_INFO("[native check] shared constants: {} draws, {} lines wrong", draws, wrong);
}

// A mesh drawn before, by what the engine binds of it: the copies its indices and its one stream are in. What it saves is the two
// caches' keys and lookups; that the game's bytes are still the copies' is asked of the store cards as there (else: that way).
struct PreparedMesh {
  u32 index_buffer, index_address, index_common, start, count, primitive, words[2], stride, stream_buffer;
  i32 base_vertex;
  u32 host_stride;
  uint64_t layout_hash;
  CachedIndices *indices;
  CachedStream *stream;
  const u8 *index_src, *guest;
  size_t index_bytes, stream_bytes;
};
PreparedMesh g_prepared_meshes[4096];
void PreparedMeshesClear() { std::memset(static_cast<void *>(g_prepared_meshes), 0, sizeof(g_prepared_meshes)); }
inline PreparedMesh &PreparedMeshSlot(const DrawMesh &mesh, u32 start_index, u32 count) {
  uint64_t h = (uint64_t(mesh.index_buffer) << 32 | start_index) * 0x9E3779B97F4A7C15ull;
  h = (h ^ (uint64_t(mesh.stream0_words[0]) << 32 | count)) * 0xD6E8FEB86659FD93ull;
  h ^= h >> 32;
  h = (h ^ (uint64_t(mesh.declaration) << 32 | mesh.declaration)) * 0x9E3779B97F4A7C15ull;
  return g_prepared_meshes[h >> 52];
}
// The copies its indices and vertices are in, asked for while the state is looked at.
inline void PreparedMeshAhead(const DrawCall &call) {
  if (!call.mesh)
    return;
  const PreparedMesh &m = PreparedMeshSlot(*call.mesh, call.start_index, call.count);
  if (m.indices) {
    __builtin_prefetch(m.indices);
    __builtin_prefetch(m.stream);
  }
}
const PreparedMesh *PreparedMeshOf(const NativeState &o, const DrawCall &call, Geometry &g) {
  if (!call.mesh || !call.indexed || !g_bound.zero_stream || !tw2de::renut_gpu::ExactStreamsOn())
    return nullptr;
  const uint64_t layout_hash = o.declaration->layout_hash;
  const DrawMesh &mesh = *call.mesh;
  const PreparedMesh &m = PreparedMeshSlot(mesh, call.start_index, call.count);
  if (m.index_buffer != mesh.index_buffer || m.start != call.start_index || m.count != call.count || m.primitive != call.primitive ||
      m.words[0] != mesh.stream0_words[0] || m.words[1] != mesh.stream0_words[1] || m.stride != mesh.stream0_stride ||
      m.stream_buffer != mesh.stream0_buffer || m.base_vertex != call.base_vertex || m.layout_hash != layout_hash || !m.indices)
    return nullptr;
  const auto *ib = GuestPtr<const d3d::IndexBuffer>(mesh.index_buffer);
  if (!ib || u32(ib->Address) != m.index_address || u32(ib->resource.Common) != m.index_common)
    return nullptr;
  CachedIndices &c = *m.indices;
  CachedStream &v = *m.stream;
  if (!c.copy || !v.copy)
    return nullptr;
  if (c.proven_flush != g_flush_serial) {
    if (!CardsProve(m.index_src, m.index_bytes, c.proven_flush, c.hash))
      return nullptr;
    c.proven_flush = g_flush_serial;
  }
  if (v.proven_flush != g_flush_serial) {
    if (!CardsProve(m.guest, m.stream_bytes, v.proven_flush, v.hash))
      return nullptr;
    v.proven_flush = g_flush_serial;
  }
  c.last_used = v.last_used = g_stream_cache_frame;
  g.first_vertex = u32(int64_t(call.base_vertex) + c.lo);
  g.vertex_range = c.max_index + 1;
  g.indexed = true;
  g.index_count = c.index_count;
  g.index_view = plume::RenderIndexBufferView(c.copy.Ref(), c.bytes, c.wide ? plume::RenderFormat::R32_UINT : plume::RenderFormat::R16_UINT);
  return &m;
}
void PreparedMeshNote(const NativeState &o, const DrawCall &call) {
  const MeshNote &n = g_mesh_note;
  const HostVertexLayout &layout = o.declaration->layout;
  if (!call.mesh || !call.indexed || !n.indices || !n.stream || layout.used_mask != 1u)
    return;
  const auto *ib = GuestPtr<const d3d::IndexBuffer>(call.mesh->index_buffer);
  if (!ib)
    return;
  PreparedMeshSlot(*call.mesh, call.start_index, call.count) = {
      call.mesh->index_buffer, u32(ib->Address), u32(ib->resource.Common), call.start_index, call.count, call.primitive,
      {call.mesh->stream0_words[0], call.mesh->stream0_words[1]}, call.mesh->stream0_stride, call.mesh->stream0_buffer,
      call.base_vertex, layout.streams[0].host_stride, o.declaration->layout_hash, n.indices, n.stream, n.index_src, n.guest,
      n.index_bytes, n.stream_bytes};
}
// A native draw's geometry: the prepared mesh (then `mesh`), or the way every draw goes.
inline bool NativeGeometry(const NativeState &o, const GuestDevice &device, const DrawCall &call, Geometry &g, const PreparedMesh *&mesh) {
  mesh = PreparedMeshOf(o, call, g);
  if (mesh) {
    ++g_native_draws.prepared;
    return true;
  }
  g_mesh_note = {};
  return PrepareGeometry(device, call, g);
}

// The mesh and the draw call, all else bound.
bool NativeMesh(NativeState &o, const GuestDevice &device, const DrawCall &call, const Geometry &geometry,
                plume::RenderCommandList *cmd, const PreparedMesh *mesh, bool repeats = false) {
  if (mesh) {
    // (its stream, its indices and the draw in one call: below)
    SetVertexBuffer(cmd, plume::RenderVertexBufferView(g_bound.zero_stream.ref, kZeroStreamSize), plume::RenderInputSlot(kZeroStreamSlot, 0));
  } else {
    GpuStreams gpu_streams;  // none: no export is pending
    if (!BindStreams(device, call, *o.vs, call.native_strides, o.declaration->layout, o.declaration->layout_hash, geometry, gpu_streams))
      return false;
    if (call.native_source == 1 && !call.up_vertices)
      NoteVbDeclarationLocked(device, o.declaration, device.Declaration());  // (for draws without one; a prepared mesh has been here)
    PreparedMeshNote(o, call);
  }
  for (u32 i = 0; i < o.color_count; ++i)
    ++o.colors[i]->writes;
  if (o.depth_counts) {
    ++o.targets.depth->writes;
    o.targets.depth->stencil_only_writes += o.depth_stencil_only;
  }
  if (o.stencil_used)
    o.targets.depth->stencil_used = true;
  Video::NoteDrawLocked();
  if (mesh && geometry.indexed) {
    plume::Deko3DDrawMesh(cmd, {plume::RenderVertexBufferView(mesh->stream->copy.Ref(), mesh->stream->bytes), geometry.index_view, geometry.index_count,
                                geometry.instance_count, u32(repeats)});
    g_bound.streams[0].set = g_bound.index_set = false;  // (what it compares with is the list's own)
  } else if (geometry.indexed) {
    SetIndexBuffer(cmd, geometry.index_view);
    cmd->drawIndexedInstanced(geometry.index_count, geometry.instance_count, 0, 0, 0);
  } else {
    cmd->drawInstanced(geometry.vertex_count, geometry.instance_count, 0, 0);
  }
  return true;
}

// A draw with the state of the native draw right before it: its constants and its mesh alone. False: not such a draw, nothing
// done.
bool NativeRepeatLocked(const u8 *device_state, const DrawCall &call, const ReplayConstants &constants, bool &drawn) {
  NativeLast &l = g_native_last;
  const uint64_t serial = render_thread::ItemSerial();
  if (!call.native_name || call.native_name != l.name || serial != l.serial + 1 || call.tessellation || !State().list_open)
    return false;
  const GuestDevice device(device_state);
  if (!SameWords<8>(l.bools, &device.dev().m_Constants.VertexShaderB[0]))
    return false;
  NativeState &o = *l.state;
  l.serial = 0;  // (left early: the next draw looks at all again)
  drawn = false;
  ++g_trace_draws;
  guest_gpu::NewDrawLocked();
  g_tw2de_draws.fetch_add(1, std::memory_order_relaxed);
  if (o.ps_found && !o.ps)
    tw2de::renut_gpu::CountDepthOnly();
  if (o.drs_note)
    DrsNoteSceneDraw(o.drs_geometry);
  Geometry geometry;
  const PreparedMesh *mesh;
  if (!NativeGeometry(o, device, call, geometry, mesh))
    return true;
  plume::RenderCommandList *cmd = State().command_list;
  NativeFloats(cmd, o, device_state, constants);
  if (NativeCheckOn()) [[unlikely]]
    NativeCheckDraw(o, device, device_state, call);
  PushSharedFirstVertex(cmd, geometry.first_vertex);
  if (NativeCheckOn()) [[unlikely]]
    o.sc.tessellation[3] = geometry.first_vertex, NativeCheckShared(o);
  if (DiagCountsOn())
    tw2de::renut_gpu::CountDrawKind(o.kind[0], o.kind[1], o.kind[2], o.kind[3]);
  // repeats: nothing was recorded since the last draw but the constants above.
  if (!NativeMesh(o, device, call, geometry, cmd, mesh, mesh && geometry.indexed))
    return true;
  drawn = true;
  l.serial = serial;
  l.pushes = g_shared_pushes;
  return true;
}

// The textures of a native draw, their words into its constants.
bool NativeTexturesLocked(NativeState &o, const GuestDevice &device, const DrawCall &call, uint64_t frame) {
  const Targets &targets = o.targets;
  PlainSweepLocked(frame);
  if (o.texture_frame == frame && !o.other_slots && o.plain_generation == g_plain_generation)
    return true;
  if (o.texture_frame == frame && o.texture_epoch == g_texture_epoch && o.depth_epoch == g_depth_epoch) {
    if (o.effects)
      for (u32 left = o.texture_mask; left; left &= left - 1)
        NativeTextureUse(o.fx[std::countr_zero(left)]);
  } else {
    g_handover_targets = &targets;
    g_draw_depth_readonly = o.depth_readonly;
    g_mag_linear = targets.color_count && targets.colors[0] && targets.colors[0]->scale.code != 0 && !targets.colors[0]->scale.Dynamic();
    const FetchFilterOverrides *filters = o.filters.Empty() ? nullptr : &o.filters;
    const u32 look = u32(g_mag_linear);  // (they change a fetch's words)
    const bool other_look = look != o.look;
    o.look = look;
    o.effects = false;
    const bool plain_same = !other_look && o.plain_generation == g_plain_generation && frame < o.plain_until;
    ++(plain_same ? o.other_slots ? g_plain_sweep_stats.part : g_plain_sweep_stats.same : g_plain_sweep_stats.whole);
    const u32 look_at = plain_same ? o.other_slots : o.texture_mask;
    if (!plain_same) {
      o.plain_generation = g_plain_generation;  // (one that changes from here on makes another)
      o.plain_until = frame + 8 + ((call.native_name >> 40) & 7u);
      o.other_slots = 0;
    }
    for (u32 left = look_at; left; left &= left - 1) {
      const u32 r = u32(std::countr_zero(left));
      if (r >= d3d::kTextureFetchSlots)
        break;
      NativeState::Slot &slot = o.At(u32(std::popcount(o.texture_mask & ((1u << r) - 1u))));
      const auto plain = [&](const TextureSlotMemo *m) {
        if (m && !m->effects && m->objects)
          PlainListLocked(*m);
        else
          o.other_slots |= 1u << r;
      };
      if (TextureSlotMemo *m = slot.memo;
          m && m->serial == slot.serial && !other_look && (MemoHolds(*m, frame) || RenewPlain(*m))) {
        if (!m->effects) {
          plain(m);
          continue;
        }
        o.other_slots |= 1u << r;
        if ((!m->fx.depth_source || m->depth_epoch == g_depth_epoch) &&
            !(m->fx.handover_surface && targets.depth == m->fx.handover_surface && !o.depth_readonly)) {
          NativeTextureUse(m->fx);
          o.effects = true;
          continue;
        }
      }
      if (!device.Texture(r))
        continue;
      // Another object renewed the entry since (a target the game swaps with another each frame): its words are this one's.
      if (TextureSlotMemo *m = slot.memo; m && slot.key && m->key == slot.key && !other_look &&
          (MemoHolds(*m, frame) || RenewPlain(*m)) &&
          (!m->fx.depth_source || m->depth_epoch == g_depth_epoch) &&
          !(m->fx.handover_surface && targets.depth == m->fx.handover_surface && !o.depth_readonly)) {
        o.sc.texture_indices[0][r] = kNullTextureSlot;
        o.sc.texture_indices[1][r] = kNullTexture3DSlot;
        o.sc.texture_indices[2][r] = kNullTextureCubeSlot;
        o.sc.texture_indices[m->dim][r] = m->index;
        o.sc.sampler_indices[r] = m->sampler;
        o.null_lines &= ~(1u << (2 * m->dim));
        o.fx[r] = m->fx;
        slot.serial = m->serial;
        plain(m);
        if (m->effects) {
          NativeTextureUse(m->fx);
          o.effects = true;
        }
        ++g_native_draws.taken_over;
        continue;
      }
      const u32 why = !slot.memo ? 0 : slot.memo->serial != slot.serial ? 1 : slot.memo->frame != frame ? 2
                      : slot.memo->epoch != g_texture_epoch ? 3 : 4;
      o.sc.texture_indices[0][r] = kNullTextureSlot;
      o.sc.texture_indices[1][r] = kNullTexture3DSlot;
      o.sc.texture_indices[2][r] = kNullTextureCubeSlot;
      TextureSlotMemo *m = FillTextureSlot(device, r, o.sc, o.fx, nullptr, filters);
      o.null_lines &= m ? ~(1u << (2 * m->dim)) : 0u;
      slot.memo = m;
      slot.serial = m ? m->serial : 0;
      slot.key = m ? m->key : 0;
      o.effects |= !m || m->effects;
      plain(m);
      ++g_native_draws.fresh_textures;
      ++g_native_draws.fresh_why[why];
    }
    g_handover_targets = nullptr;
    g_draw_depth_readonly = false;
    if (look_at) {
      // As DrawStateLocked: the vertex shader's previous-frame textures, and constant 914 from the words (then its pipeline is looked up again).
      if (o.vertex_textures)
        for (u32 left = o.vs->entry->textureFetchMask; left; left &= left - 1)
          if (const u32 r = u32(std::countr_zero(left)); o.sc.texture_indices[0][r] != kNullTextureSlot) {
            o.sc.texture_indices[1][r] = o.sc.texture_indices[0][r];
            o.null_lines &= ~(1u << 2);
          }
      if (tw2de::renut_gpu::WordFxSpecOn()) {
        u32 words = 0;
        for (u32 left = o.texture_mask; left; left &= left - 1)
          words |= o.sc.texture_indices[0][std::countr_zero(left)];
        words |= kNullTextureSlot;
        const u32 fx = (((words >> kExpAdjustShift) & 15u) ? 1u : 0u) | (((words >> kDrsCodeShift) & kDrsCodeMax) ? 2u : 0u);
        if (((o.key.reserved >> 8) & 7u) != fx) {
          o.key.reserved = (o.key.reserved & ~0x700u) | fx << 8;
          o.prebuild_epoch = ~uint64_t(0);
        }
      }
    }
    o.texture_frame = frame;
    o.texture_epoch = g_texture_epoch;
    o.depth_epoch = g_depth_epoch;
  }
  return true;
}

// The same state into targets that are made anew (dynamic resolution's next step): of the same formats and samples the pipeline is the same;
// the images, the viewport and the scales in the constants are put into the object.
bool NativeRetarget(NativeState &o, const NativeTargets &set, const ViewportState &v) {
  const Targets &t = set.targets;
  const auto same = [](const HostSurface *x, const HostSurface *y) {
    return x == y || (x && y && x->format == y->format && x->samples == y->samples);
  };
  if (t.color_count != o.targets.color_count || t.stand_in != o.targets.stand_in || !same(t.depth, o.targets.depth) ||
      v.screen_space != o.viewport.screen_space)
    return false;
  for (u32 i = 0; i < t.color_count; ++i)
    if (!same(t.colors[i], o.targets.colors[i]))
      return false;
  o.targets = t;
  o.viewport = v;
  o.color_count = 0;
  for (u32 i = 0; i < t.color_count && i < o.key.color_count; ++i)
    if ((o.key.color_mask >> (4 * i)) & 0xF)
      o.colors[o.color_count++] = t.colors[i];
  o.drs_note = t.depth && t.color_count && t.colors[0] && (t.colors[0]->scale.drs || t.colors[0]->scale.Dynamic());
  std::memcpy(o.sc.screen_scale, v.screen_scale, sizeof(o.sc.screen_scale));
  std::memcpy(o.sc.screen_offset, v.screen_offset, sizeof(o.sc.screen_offset));
  o.sc.viewport_size[0] = v.guest_size[0];
  o.sc.viewport_size[1] = v.guest_size[1];
  o.sc.resolution_scale = set.factor;
  o.sc.drs_step = set.step;
  std::memcpy(o.sc.pixel_origin, v.pixel_origin, sizeof(o.sc.pixel_origin));
  o.rest = NativeRestOf(o.sc);
  NativeLinesOf(o);
  o.texture_frame = ~uint64_t(0);  // (a filter of its textures can go by the target's scale)
  return true;
}

// It samples a resolve of the scene that the early upscale or FSR 3.1 writes again first (DrawStateLocked: samples_scene).
bool NativeReadsScene(const NativeState &o, const GuestDevice &device) {
  if (g_early_fsr.resolves.empty())
    return false;
  for (u32 left = o.texture_mask; left; left &= left - 1) {
    const u32 r = u32(std::countr_zero(left));
    const u32 va = r < d3d::kTextureFetchSlots ? device.Texture(r) : 0;
    for (const SceneResolve &sr : g_early_fsr.resolves)
      if (va && sr.dest_va == va)
        return true;
  }
  return false;
}

// Another draw into the same with the same shaders and states (l.base), right after the last: only its textures and its mesh are
// other ones. False: not that, or its textures need more (nothing is drawn then; the way after it does all).
bool NativeSiblingLocked(const u8 *device_state, const DrawCall &call, const ReplayConstants &constants, bool &drawn) {
  NativeLast &l = g_native_last;
  const uint64_t serial = render_thread::ItemSerial();
  if (!call.native_name || !call.native_base || call.native_base != l.base || serial != l.serial + 1 || call.tessellation || !State().list_open)
    return false;
  const GuestDevice device(device_state);
  if (!SameWords<8>(l.bools, &device.dev().m_Constants.VertexShaderB[0]))
    return false;
  const NativeState &p = *l.state;
  NativeState *found = FindNativeState(call.native_name);
  if (!found) {
    found = DeriveNativeState(call.native_name, call.native_base, &p);
    if (!found)
      return false;
    ++g_native_draws.derived;
  }
  NativeState &o = *found;
  PreparedMeshAhead(call);
  __builtin_prefetch(&o.sc.texture_indices[0][0]);
  __builtin_prefetch(&o.sc.sampler_indices[0]);
  if (o.set != p.set || o.set_version != p.set_version || o.rest != p.rest || o.pipeline != p.pipeline || o.vs != p.vs || o.ps != p.ps ||
      o.ab_off != p.ab_off || o.prebuild_epoch != p.prebuild_epoch)
    return false;
  if (NativeReadsScene(o, device))
    return false;
  if (!NativeTexturesLocked(o, device, call, TextureFrameLocked()) || o.prebuild_epoch != p.prebuild_epoch)
    return false;
  if (l.layouts != g_layout_changes || g_bound.generation != l.generation || !g_bound.framebuffer || !g_bound.layout || g_bound.pipeline != o.pipeline ||
      !g_bound.viewport_set || !State().list_open)
    return false;  // (a texture that was made or changes its layout can have ended the pass)
  l.serial = 0;
  drawn = false;
  ++g_trace_draws;
  guest_gpu::NewDrawLocked();
  g_tw2de_draws.fetch_add(1, std::memory_order_relaxed);
  if (o.ps_found && !o.ps)
    tw2de::renut_gpu::CountDepthOnly();
  if (o.drs_note)
    DrsNoteSceneDraw(o.drs_geometry);
  Geometry geometry;
  const PreparedMesh *mesh;
  if (!NativeGeometry(o, device, call, geometry, mesh))
    return true;
  plume::RenderCommandList *cmd = State().command_list;
  NativeFloats(cmd, o, device_state, constants);
  if (NativeCheckOn()) [[unlikely]]
    NativeCheckDraw(o, device, device_state, call);
  o.sc.tessellation[3] = geometry.first_vertex;
  PushSharedConstants(cmd, o.sc, (l.pushes == g_shared_pushes ? kRestLines | (o.null_lines & l.null_lines) : 0u) | NativeUnreadLines(o));
  if (NativeCheckOn()) [[unlikely]]
    NativeCheckShared(o);
  g_held_fetch_slots_zero = true;
  if (DiagCountsOn())
    tw2de::renut_gpu::CountDrawKind(o.kind[0], o.kind[1], o.kind[2], o.kind[3]);
  if (!NativeMesh(o, device, call, geometry, cmd, mesh))
    return true;
  drawn = true;
  l.serial = serial;
  l.pushes = g_shared_pushes;
  l.null_lines = o.null_lines;
  l.name = call.native_name;
  l.state = &o;
  return true;
}

// Why draws that went the whole way left no object, a bit each (DrawStateLocked: the mesh repeat's numbers, 14 after the output phase began).
void NativeWhyNote(const DrawCall &call, u32 why, uint64_t vs, uint64_t ps) {
  static uint64_t draws = 0, bits[16] = {}, unnamed = 0, by_source[10] = {};
  static std::map<std::tuple<u32, uint64_t, uint64_t>, u32> pairs;
  static std::atomic<int8_t> on_once_{-1};  // tw2de (2026-12-28, from mf2_nx): rex/once.h, no guard
  const bool on = rex::OnceFlag(on_once_, [&] { return bool(REXCVAR_GET(log_native_draws)); });
  if (!on)
    return;
  ++draws;
  unnamed += !call.native_name;
  by_source[std::min<u32>(g_decl_source, 9)] += (why >> 6) & 1u;
  for (u32 b = 0; b < 16; ++b)
    bits[b] += (why >> b) & 1u;
  if (why)
    ++pairs[{why, vs, ps}];
  if (draws < 20000)
    return;
  std::string line;
  for (u32 b = 0; b < 16; ++b)
    if (bits[b])
      line += fmt::format(" {}:{:.1f}%", b, 100.0 * double(bits[b]) / double(draws));
  RGPU_INFO("[native whole] {} draws the whole way, {} without a name; no object (2 export, tessellation or UP, 3 points or rectangles, 4 diagnostics or motion, "
            "5 skin once, 6 declaration, 7 fetch data, 8 the picture's copies, 9 screen space, 10 textures, 11 memos, 12 targets, 13 instances, 14 after the "
            "output phase began):{}; declarations' sources of 6: {} {} {} {} {} {} {} {} {} {}", draws, unnamed, line, by_source[0], by_source[1], by_source[2], by_source[3],
            by_source[4], by_source[5], by_source[6], by_source[7], by_source[8], by_source[9]);
  std::vector<std::pair<u32, std::tuple<u32, uint64_t, uint64_t>>> order;
  for (const auto &[k, c] : pairs)
    order.emplace_back(c, k);
  std::sort(order.rbegin(), order.rend());
  for (size_t i = 0; i < order.size() && i < 16; ++i)
    RGPU_INFO("[native whole]   {:X}: vs {:016X} ps {:016X}: {}", std::get<0>(order[i].second), std::get<1>(order[i].second), std::get<2>(order[i].second),
              order[i].first);
  draws = unnamed = 0;
  std::fill(std::begin(bits), std::end(bits), 0), std::fill(std::begin(by_source), std::end(by_source), 0);
  pairs.clear();
}

// The modes no native draw is made in (a GPU profile's timed frame, a frame dump, the watch, motion vectors, fur shells), looked at
// once a texture frame. The promotions of the output phase are looked at by the draw (-5).
bool NativePlainModesLocked() {
  static uint64_t frame = ~uint64_t(0);
  static bool plain = false;
  if (const uint64_t now = TextureFrameLocked(); now != frame) {
    frame = now;
    plain = !gpu_profile::Timed() && !FrameDumpOn() && !WatchOn() && MotionMode() == 0 &&
            tw2de::renut_gpu::FurShellEvery() <= 1 && tw2de::renut_gpu::PortraitFurShellEvery() <= 1;
  }
  return plain;
}

// 1 drawn, 0 dropped where the whole way drops it, below 0 not taken (NativeDrawReport's numbers): nothing recorded, the draw
// goes the whole way. Everything the state gives comes from the object; what a new frame or another target, texture or pipeline can
// have changed is looked up again and kept (its test: tw2de_native_state_verify's, run 5: 0 wrong of 760,000).
int NativeStateDrawLocked(const u8 *device_state, const DrawCall &call, const ReplayConstants *replay) {
  if (!call.native_name || !replay || !replay->vs_dirty)
    return -1;
  NativeState *found = FindNativeState(call.native_name);
  if (!found) {
    found = DeriveNativeState(call.native_name, call.native_base);
    if (!found)
      return -2;
    ++g_native_draws.derived;
  }
  NativeState &o = *found;
  __builtin_prefetch(o.slots);
  __builtin_prefetch(&o.sc.texture_indices[0][0]);
  __builtin_prefetch(&o.sc.sampler_indices[0]);
  __builtin_prefetch(o.line_ids);
  __builtin_prefetch(&o.targets);
  __builtin_prefetch(&o.viewport);
  PreparedMeshAhead(call);
  if (call.tessellation || !call.native_declaration)
    return -3;
  const uint64_t frame = TextureFrameLocked();
  // Right behind a native draw: nothing was done between, so what is not of the state itself is as that one found it.
  const bool follows = g_native_last.serial && g_native_last.serial + 1 == render_thread::ItemSerial() && State().list_open &&
                       g_bound.generation == g_native_last.generation && g_native_last.frame == frame;
  g_native_draws.follows += follows;
  if (!follows) {
  if (!NativePlainModesLocked() || g_dump.probe_target || !g_dump.pending.empty() || !tw2de::renut_gpu::PushPointOnly())
    return -4;
  if (call.native_source == 6 && !g_output_phase && tw2de::RenderHeight() != 720 && EarlyUpscaleOn())
    return -5;  // (the GUI's first draw begins the output phase)
  if (AnyPendingExports() || g_colour_take_pending_count || PendingMipsLocked())
    return -6;
  }
  if (o.marks_scene && g_motion_target.cleared_frame != g_motion_target.frame)
    return -14;
  const GuestDevice device(device_state);
  if (!device.valid())
    return -3;
  if (NativeReadsScene(o, device))
    return -17;
  if (!Video::EnsureCommandListLocked())
    return -7;
  VideoState &s = State();
  SyncBound(s);
  if (!EnsurePushedBuffers())
    return -7;
  ShaderRecord *vs = FindShaderLocked(device.VertexShader(), RecordKind::VertexShader);
  ShaderRecord *ps = FindShaderLocked(device.PixelShader(), RecordKind::PixelShader);
  if (!vs || vs != o.vs || ps != o.ps_found || !vs->entry || (o.ps && !o.ps->entry) || call.native_declaration != o.declaration)
    return -8;
  const d3d::Device &dev = device.dev();
  for (u32 i = 0; i < 8; ++i) {
    u32 word;
    std::memcpy(&word, reinterpret_cast<const u8 *>(&dev.m_Constants.VertexShaderB[0]) + 4 * i, 4);
    if (__builtin_bswap32(word) != o.sc.booleans[i])
      return -9;
  }
  // The targets, by their shared record; the viewport and what the scale gives only when that is another.
  if (!o.set)
    o.set = NativeTargetsFor(device);
  NativeTargets &set = *o.set;
  if (!(follows && o.set == g_native_last.set && g_native_last.set_version == set.version) && !NativeTargetsHold(set) &&
      !NativeTargetsRenew(set, device))
    return -10;
  if (o.set_version != set.version) {
    if (!NativeRetarget(o, set, ComputeViewport(device, set.targets)))
      return -10;
    o.set_version = set.version;
    ++g_native_draws.fresh_targets;
  }
  const Targets &targets = o.targets;
  if (NativeOutputPhase() && NativePromotes(targets))
    return -5;
  // tw2de (2026-12-28): a draw that only reads the depth leaves the hand-over as it is (BindTargets binds the image for reading).
  if (targets.depth && targets.depth->handed && !o.depth_readonly)
    return -11;
  for (u32 i = 0; i < targets.color_count; ++i)
    if (targets.colors[i]->handed)
      return -11;
  const auto exporting = [](const ShaderRecord *r) {
    u32 any = 0;
    if (r && r->entry)
      for (const u32 m : r->entry->memExportConstants)
        any |= m;
    return any != 0;
  };
  if (o.exporting < 0)
    o.exporting = exporting(o.vs) || exporting(o.ps_found);
  const plume::RenderBuffer *memexport = MemExportBufferLocked(s);
  if (o.exporting || !memexport || memexport->getDeviceAddress() != o.sc.memexport_address)
    return -13;
  // The textures. In a new frame, or when a binding changed, each slot's entry of the textures' memo says whether its words are
  // still right: the first draw that samples a texture in a frame looks at its content and renews the entry, every other one
  // only compares two numbers. (A slot with no texture set keeps the words of none.)
  if (!NativeTexturesLocked(o, device, call, frame))
    return -16;
  // The pipeline: looked up again when one was finished since (a generic one stands in until then).
  if (const uint64_t prebuild = PrebuildEpochLocked();
      o.prebuild_epoch != prebuild || o.ab_off != tw2de::renut_gpu::g_ab_off.load(std::memory_order_relaxed)) {
    if (o.ab_off != tw2de::renut_gpu::g_ab_off.load(std::memory_order_relaxed))
      return -15;
    plume::RenderShader *host_vs = GetHostShader(vs), *host_ps = o.ps ? GetHostShader(ps) : nullptr;
    if (!host_vs || (o.ps && !host_ps))
      return -15;
    plume::RenderPipeline *made = GetPipelineLocked(o.key, {host_vs, host_ps, &o.declaration->layout});
    if (!made)
      return -15;
    o.pipeline = made;
    o.prebuild_epoch = prebuild;
    ++g_native_draws.fresh_pipeline;
  }

  // From here on it is drawn.
  const rtw::Scope rtw_draw(rtw::kDraw);
  ++g_trace_draws;
  guest_gpu::NewDrawLocked();
  g_tw2de_draws.fetch_add(1, std::memory_order_relaxed);
  g_decl_va = device.Declaration();
  g_decl_source = call.native_source;
  g_decl_vs = vs;
  if (o.ps_found && !o.ps)
    tw2de::renut_gpu::CountDepthOnly();
  NoteOverlayResolutionsLocked(targets.depth, o.scene_colour);
  if (o.drs_note)
    DrsNoteSceneDraw(o.drs_geometry);
  Geometry geometry;
  const PreparedMesh *mesh;
  if (!NativeGeometry(o, device, call, geometry, mesh))
    return 0;
  plume::RenderCommandList *cmd = s.command_list;
  NativeFloats(cmd, o, device_state, *replay);
  tw2de::renut_gpu::CountPushedConstants(1, 2);
  if (NativeCheckOn()) [[unlikely]]
    NativeCheckDraw(o, device, device_state, call);
  o.sc.tessellation[3] = geometry.first_vertex;
  // The buffer holds the last native draw's when nothing was pushed since: with the same rest only the texture words can differ.
  // With another, the lines that have the same number are the same.
  u32 same = g_held_fetch_slots_zero ? kFetchSlotLines : 0u;
  if (g_native_last.pushes == g_shared_pushes) {
    if (g_native_last.rest == o.rest) {
      same = kRestLines;
    } else {
      same = 0;
      for (u32 i = 0; i < 14; ++i)
        same |= u32(o.line_ids[i] == g_native_last.line_ids[i]) << (kRestFirstLine + i);
      same &= ~(1u << kMeshWordLine);
    }
    same |= o.null_lines & g_native_last.null_lines;
  }
  PushSharedConstants(cmd, o.sc, same | NativeUnreadLines(o));
  if (NativeCheckOn()) [[unlikely]]
    NativeCheckShared(o);
  g_held_fetch_slots_zero = true;
  tw2de::renut_gpu::CountSharedConstants(false);
  if (DiagCountsOn())
    tw2de::renut_gpu::CountDrawKind(o.kind[0], o.kind[1], o.kind[2], o.kind[3]);
  NativeLast &l = g_native_last;
  const bool bound_already = l.serial && l.serial + 1 == render_thread::ItemSerial() && l.set == o.set &&
                             l.set_version == o.set_version && l.layouts == g_layout_changes && g_bound.framebuffer &&
                             l.depth_readonly == o.depth_readonly && l.depth_writes == (o.depth_counts && !o.depth_stencil_only);
  if (!g_colour_cover.empty())
    ColourCoverDrawLocked(targets, o.viewport, o.key.color_mask);
  if (!bound_already) {
  g_colour_ho_draw_checked = true;
  g_draw_depth_readonly = o.depth_readonly;
  const bool bound = BindTargets(targets);
  g_draw_depth_readonly = false;
  g_colour_ho_draw_checked = false;
  if (!bound)
    return 0;
  EdramCarryLocked(targets);
  HalfDepthNoteLocked(o.ps, targets, o.key);
  }
  SetViewport(cmd, o.viewport.viewport, o.viewport.scissor, targets.color_count);
  if (!g_bound.layout) {  // a carry drew with its own
    cmd->setGraphicsPipelineLayout(s.draw_layout.get());
    cmd->setGraphicsDescriptorSet(s.texture_set.get(), 0);
    cmd->setGraphicsDescriptorSet(s.texture_set.get(), 1);
    cmd->setGraphicsDescriptorSet(s.texture_set.get(), 2);
    cmd->setGraphicsDescriptorSet(s.sampler_set.get(), 3);
    cmd->setGraphicsDescriptorSet(s.texture_set.get(), 4);
    g_bound.layout = true;
    g_bound.pipeline = nullptr;
    std::fill(std::begin(g_bound.root_set), std::end(g_bound.root_set), false);
    std::fill(std::begin(g_bound.constant_sets), std::end(g_bound.constant_sets), nullptr);
  }
  if (g_bound.pipeline != o.pipeline) {
    if (!tw2de::renut_gpu::record::IsProxy(cmd))
      tw2de::renut_gpu::BeforePipelineBind(o.pipeline);
    cmd->setPipeline(o.pipeline);
    g_bound.pipeline = o.pipeline;
  }
  if (o.biased)
    cmd->setDepthBias(o.bias[0], 0.0f, o.bias[1]);
  if (o.blends_constant &&
      !(g_bound.blend_constant_set && std::memcmp(o.blend_constant, g_bound.blend_constant, sizeof(o.blend_constant)) == 0) &&
      SetBlendConstant(cmd, o.blend_constant)) {
    std::memcpy(g_bound.blend_constant, o.blend_constant, sizeof(o.blend_constant));
    g_bound.blend_constant_set = true;
  }
  plume::Deko3DBindUniform(cmd, 0, g_pushed_buffers.address, kFloatConstantsUboBytes);
  plume::Deko3DBindUniform(cmd, 1, g_pushed_buffers.address + kPushedFloatStride, kFloatConstantsUboBytes);
  plume::Deko3DBindUniform(cmd, 2, g_pushed_buffers.address + kPushedSharedOffset, u32(sizeof(SharedConstants)));
  if (!g_bound.shared_words_set) {  // the list's first draw
    plume::Deko3DSetSharedWords(cmd, &g_bound.pushed_shared, u32(sizeof(SharedConstants)));
    g_bound.shared_words_set = true;
  }
  std::fill(std::begin(g_bound.constant_sets), std::end(g_bound.constant_sets), nullptr);
  if (!NativeMesh(o, device, call, geometry, cmd, mesh))
    return 0;
  l.pushes = g_shared_pushes;
  l.rest = o.rest;
  std::memcpy(l.line_ids, o.line_ids, sizeof(l.line_ids));
  l.null_lines = o.null_lines;
  l.set = o.set;
  l.set_version = o.set_version;
  l.effects = o.effects;
  l.depth_readonly = o.depth_readonly;
  l.depth_writes = o.depth_counts && !o.depth_stencil_only;
  l.name = call.native_name;
  l.base = call.native_base;
  l.generation = g_bound.generation;
  l.frame = frame;
  l.layouts = g_layout_changes;
  l.serial = render_thread::ItemSerial();
  l.state = &o;
  std::memcpy(l.bools, &dev.m_Constants.VertexShaderB[0], sizeof(l.bools));
  return 1;
}
}  // namespace

bool NativeStateOn() {
  static std::atomic<int8_t> once{-1};
  return tw2de::OnceFlag(once, [] { return !REXCVAR_GET(tw2de_native_state_verify); });
}

// What the draw's vertices are read by, as DrawStateLocked finds it.
static void NativeDeclarationOf(const GuestDevice &device, ShaderRecord &vs, DrawCall &call) {
  if (const u32 va = device.Declaration()) {
    if (va != g_last_declaration_va) {
      g_last_declaration = FindRecord<VertexDeclarationRecord>(va, RecordKind::VertexDeclaration);
      g_last_declaration_va = g_last_declaration ? va : 0;
    }
    call.native_declaration = g_last_declaration_va == va ? g_last_declaration : NativeDeclarationLocked(va);
    call.native_source = 1;
    return;
  }
  if (vs.bound_declaration) {
    call.native_declaration = vs.bound_declaration.get();
    call.native_strides = vs.bound_strides;
    call.native_source = 2;
    return;
  }
  if (const uint64_t key = vs.entry->vertexInputCount ? VertexBufferKey(device) : 0)
    if (const VertexBufferDeclaration *const found = VbDeclFind(key, false))
      if (const VertexDeclarationRecord *record = NativeDeclarationLocked(found->declaration_va)) {
        call.native_declaration = record;
        call.native_strides = found->strides;
        call.native_source = 5;
        return;
      }
  if (const VertexDeclarationRecord *bound = GuestBoundDeclarationLocked(vs)) {
    call.native_declaration = bound;
    call.native_strides = vs.guest_bound_strides;
    call.native_source = 6;
  } else if (const VertexDeclarationRecord *fetch = ShaderFetchDeclarationLocked(vs)) {
    call.native_declaration = fetch;
    call.native_strides = vs.fetch_strides;
    call.native_source = 3;
  }
}

// The name of the state the game set, from its own words: all of it that a draw's object is made of (what else changes one is looked at by
// NativeStateDrawLocked). Of the textures only the slots the two shaders sample. The words are compared with those of the draw before: only what is
// another is hashed again.
void NativeNameOfLocked(const u8 *device_state, DrawCall &call, DrawMesh &mesh, bool live) {
  call.native_name = call.native_base = 0;
  call.mesh = nullptr;
  const GuestDevice device(device_state);
  if (!device.valid() || call.tessellation)
    return;
  // tw2de (2026-12-28): a draw with its vertices given along (Draw*VerticesUP, Begin*Vertices) has a name too, its stride in it: its mesh goes the way
  // every draw's does (NativeGeometry, NativeMesh), the state is prepared.
  const u32 given = call.up_vertices ? call.up_stride | 0x80000000u : 0u;
  const u32 kind = given | (NativeOutputPhase() ? 0x40000000u : 0u);  // (2026-12-29)
  // tw2de (2026-12-28): the name made last, while our setters have changed nothing (cpu/tw2de_native_setters.h g_state_changes): the words not looked at.
  struct Made {
    const u8 *device = nullptr;
    u32 changes = 0, primitive = 0, given = 0, slots = 0;
    uint64_t name = 0, base = 0, textures = 0;
    const VertexDeclarationRecord *declaration = nullptr;
  };
  static Made made;
  const auto mesh_of = [&] {
    if (!call.indexed || given)
      return;
    mesh.declaration = u32(reinterpret_cast<uintptr_t>(call.native_declaration) >> 4);
    mesh.index_buffer = device.Indices();
    mesh.stream0_words[0] = device.VertexFetchWord(95, 0), mesh.stream0_words[1] = device.VertexFetchWord(95, 1);
    mesh.stream0_stride = call.native_strides ? call.native_strides[0] : u32(device.U8(d3d::kDeviceOffsetStreamStrides)) * 4;
    mesh.stream0_buffer = device.U32(d3d::kDeviceOffsetStreamSources);
    call.mesh = &mesh;
  };
  struct Slot {
    u32 fetch[6], texture, slot;
  };
  static Slot held[d3d::kTextureFetchSlots] = {};
  static uint64_t hashes[d3d::kTextureFetchSlots] = {};
  if constexpr (!TW2DE_OLD_RENDER_PATH) {
    if (live && made.device == device_state && made.given == kind && made.changes == tw2de::native::g_state_changes && made.primitive == u32(call.primitive)) {
      // (2026-12-29) Of the textures only the slots that changed.
      if (const u32 changed = tw2de::native::g_texture_changes & made.slots) {
        const d3d::Device &dev = device.dev();
        for (u32 left = changed; left; left &= left - 1) {
          const u32 r = u32(std::countr_zero(left));
          Slot s;
          std::memcpy(s.fetch, &dev.m_Constants.TextureFetch[r], sizeof(s.fetch));
          s.texture = device.Texture(r), s.slot = r + 1;
          if (!SameWords<8>(&s, &held[r])) {
            made.textures -= hashes[r];
            held[r] = s;
            hashes[r] = XXH3_64bits(&s, sizeof(s));
            made.textures += hashes[r];
          }
        }
        tw2de::native::g_texture_changes &= ~made.slots;
        made.name = (made.base ^ (made.textures * 0x9E3779B97F4A7C15ull)) | 1u;
        ++g_native_draws.same_words;
      }
      call.native_declaration = made.declaration;
      call.native_source = 1;
      call.native_name = made.name, call.native_base = made.base;
      mesh_of();
      ++g_native_draws.same_name;
      if (!NativeCheckOn()) [[likely]]
        return;
    } else {
      made.device = nullptr;
    }
  }
  const uint64_t remembered = made.device ? made.name : 0;  // (tw2de_native_draw_check: it has to be the one made below)
  const u32 vs_va = device.VertexShader(), ps_va = device.PixelShader();
  ShaderRecord *vs = FindShaderLocked(vs_va, RecordKind::VertexShader);
  const ShaderRecord *ps = FindShaderLocked(ps_va, RecordKind::PixelShader);
  if (!vs || !vs->entry || (ps && !ps->entry))
    return;
  NativeDeclarationOf(device, *vs, call);
  if (!call.native_declaration || (given && call.native_source != 1))
    return;
  const u32 slots = (vs->entry->textureFetchMask | (ps ? ps->entry->textureFetchMask : 0u)) & ((1u << d3d::kTextureFetchSlots) - 1u);
  const d3d::Device &dev = device.dev();
  struct Words {
    const ShaderRecord *vs, *ps;
    const VertexDeclarationRecord *declaration;
    uint64_t source, layout;
    u32 strides[d3d::kMaxStreams];
    u32 vs_va, ps_va, slots, primitive;
    u32 control[12], values[17], window[3], bools[8], misc[8];
    u32 targets[d3d::kMaxRenderTargets + 1][4];
  };
  static_assert(sizeof(Words) % 8 == 0 && std::has_unique_object_representations_v<Words>);
  Words w;
  w.vs = vs, w.ps = ps, w.declaration = call.native_declaration;
  w.source = u32(call.native_source), w.layout = call.native_declaration->layout_hash;
  if (call.native_strides)
    std::memcpy(w.strides, call.native_strides, sizeof(w.strides));
  else
    std::memset(w.strides, 0xFF, sizeof(w.strides));
  w.vs_va = vs_va, w.ps_va = ps_va, w.slots = slots, w.primitive = call.primitive;
  std::memcpy(w.control, &dev.m_ControlPacket, sizeof(w.control));
  w.control[3] = 0;  // HiControl: nothing here
  std::memcpy(w.values, &dev.m_ValuesPacket.ColorMask, sizeof(w.values));  // to the viewport's last
  std::memcpy(w.window, &dev.m_WindowPacket, sizeof(w.window));
  std::memcpy(w.bools, &dev.m_Constants.VertexShaderB[0], sizeof(w.bools));
  w.misc[0] = device.U32(0x2A50), w.misc[1] = device.U32(0x2A54);  // the depth bias
  w.misc[2] = device.U32(0x2A00), w.misc[3] = device.U32(0x29C0);  // the samples' mask, the half pixel
  std::memcpy(&w.misc[4], dev.m_TessellatorPacket, 8);             // the points' sizes
  w.misc[6] = device.U32(d3d::kDeviceOffsetPredication), w.misc[7] = kind;
  for (u32 i = 0; i <= d3d::kMaxRenderTargets; ++i)
    SurfaceDescWords(device.Target(i), w.targets[i]);
  static_assert(offsetof(d3d::ValuesPacket, VportZOffset) + 4 - offsetof(d3d::ValuesPacket, ColorMask) == sizeof(w.values));
  static Words last{};
  static uint64_t base = 0;
  if (!SameWords<sizeof(Words) / 4>(&w, &last)) {
    last = w;
    base = XXH3_64bits(&w, sizeof(w)) | 1u;
  }
  uint64_t textures = 0;
  for (u32 left = slots; left; left &= left - 1) {
    const u32 r = u32(std::countr_zero(left));
    Slot s;
    std::memcpy(s.fetch, &dev.m_Constants.TextureFetch[r], sizeof(s.fetch));
    s.texture = device.Texture(r), s.slot = r + 1;
    if (!SameWords<8>(&s, &held[r])) {
      held[r] = s;
      hashes[r] = XXH3_64bits(&s, sizeof(s));
    }
    textures += hashes[r];
  }
  call.native_base = base;
  call.native_name = (base ^ (textures * 0x9E3779B97F4A7C15ull)) | 1u;
  mesh_of();
  if (remembered && remembered != call.native_name) [[unlikely]] {
    static uint32_t wrong = 0;
    if (wrong++ < 24)
      RGPU_WARN("[native check] a remembered name is not the draw's: vs {:016X} ps {:016X}, base {}", vs->hash, ps ? ps->hash : 0, made.base == base);
  }
  if (live)
    tw2de::native::g_texture_changes &= ~slots;  // (looked at above)
  if (!TW2DE_OLD_RENDER_PATH && live && call.native_source == 1 && (ps || !ps_va))
    made = {device_state, tw2de::native::g_state_changes, u32(call.primitive), kind, slots, call.native_name, call.native_base, textures, call.native_declaration};
}

bool NativeRepeatDrawLocked(const u8 *device_state, const DrawCall &call, const ReplayConstants &constants) {
  if (!NativePlainModesLocked()) [[unlikely]]
    return false;
  bool drawn;
  if (NativeRepeatLocked(device_state, call, constants, drawn))
    ++g_native_draws.repeated;
  else if (NativeSiblingLocked(device_state, call, constants, drawn))
    ++g_native_draws.siblings;
  else
    return false;
  ++(drawn ? g_native_draws.drawn : g_native_draws.dropped);
  NativeDrawReport();
  return true;
}
bool NativeDrawLocked(const u8 *device_state, const DrawCall &call, const ReplayConstants &constants) {
  const int taken = NativeStateDrawLocked(device_state, call, &constants);
  ++(taken == 1 ? g_native_draws.drawn : taken == 0 ? g_native_draws.dropped : g_native_draws.refused[std::min(-taken, 19)]);
  NativeDrawReport();
  if (taken < 0) {
    return false;
  }
  g_repeat.armed = false;
  g_mesh_repeat.armed = false;
  return true;
}
#else
bool NativeStateOn() { return false; }
void NativeNameOfLocked(const u8 *, DrawCall &, DrawMesh &, bool) {}
bool NativeDrawLocked(const u8 *, const DrawCall &, const ReplayConstants &) { return false; }
bool NativeRepeatDrawLocked(const u8 *, const DrawCall &, const ReplayConstants &) { return false; }
#endif  // PLUME_DEKO3D
