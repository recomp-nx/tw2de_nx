// TW2 (2026-12-28): included by draw.cpp. The game's water and heat haze are drawn into the scene while they read the scene as it was before them: it
// resolves the colour and the depth, then draws a few meshes that sample both destinations. The destinations' content is still in the targets' images
// (the hand-overs), so both were copied whole before the first of these meshes, 1.6 ms of GPU, for a barrel of water and a torch 60 pixels wide.
// Here such a mesh is drawn into scratch targets of the same size and format: the rectangle it can touch is copied there first, what it reads
// stays where it is, untouched. The rectangles go back into the targets when something else needs these (SmallDrawEndLocked): mostly
// the next resolve into the same destinations, whose old content is dead then.
// The rectangle: the vertex shaders listed put the position (16-bit, 0 to 1) through c48 * p + c49, the matrix c0-c2 and the matrix c4-c7: here the same
// for each triangle, clipped to the view and culled as the draw's are (a haze's box around the camera shows none of its faces).
namespace {
struct SmallDraws {
  struct Side {
    HostSurface *target = nullptr;  // what the draws go into in place of (null: none now)
    uint64_t generation = 0;
    HostSurface scratch;
    std::vector<plume::RenderRect> rects;  // of the scratch that hold the target's picture, in host pixels; no two overlap
  };
  Side colour, depth;
  uint64_t drawn = 0, skipped = 0, large = 0, ended = 0, parts = 0;
};
SmallDraws g_small;

inline bool SmallOverlap(const plume::RenderRect &a, const plume::RenderRect &b) {
  return a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
}
// 'r' without what 'have' covers.
void SmallMissing(const plume::RenderRect &r, const std::vector<plume::RenderRect> &have, size_t from, std::vector<plume::RenderRect> &out) {
  for (size_t i = from; i < have.size(); ++i) {
    const plume::RenderRect &h = have[i];
    if (!SmallOverlap(r, h))
      continue;
    const int32_t top = std::max(r.top, h.top), bottom = std::min(r.bottom, h.bottom);
    if (r.top < top)
      SmallMissing(plume::RenderRect(r.left, r.top, r.right, top), have, i + 1, out);
    if (bottom < r.bottom)
      SmallMissing(plume::RenderRect(r.left, bottom, r.right, r.bottom), have, i + 1, out);
    if (r.left < h.left)
      SmallMissing(plume::RenderRect(r.left, top, h.left, bottom), have, i + 1, out);
    if (h.right < r.right)
      SmallMissing(plume::RenderRect(h.right, top, r.right, bottom), have, i + 1, out);
    return;
  }
  out.push_back(r);
}

// The rectangles of one image to the same place of another of its size and format.
bool SmallCopyLocked(HostSurface *from, HostSurface *to, const std::vector<plume::RenderRect> &rects) {
  if (rects.empty())
    return true;
  auto &s = State();
  std::unique_ptr<plume::RenderPipeline> *pipeline;
  if (from->depth) {
    static std::unordered_map<uint32_t, std::unique_ptr<plume::RenderPipeline>> depth_pipelines;
    pipeline = &depth_pipelines[uint32_t(from->format)];
  } else {
    pipeline = &s.resolve_copy_pipelines[uint32_t(from->format)];  // DrawResolveCopy's
  }
  if (!*pipeline) {
    plume::RenderGraphicsPipelineDesc desc;
    desc.pipelineLayout = s.utility_layout.get();
    desc.vertexShader = s.present_vs.get();
    desc.pixelShader = from->depth ? s.depth_downsample_ps.get() : s.resolve_copy_ps.get();
    if (!desc.vertexShader || !desc.pixelShader)
      return false;
    desc.primitiveTopology = plume::RenderPrimitiveTopology::TRIANGLE_LIST;
    desc.cullMode = plume::RenderCullMode::NONE;
    if (from->depth) {
      desc.renderTargetCount = 0;
      desc.depthTargetFormat = from->format;
      desc.depthEnabled = true;
      desc.depthWriteEnabled = true;
      desc.depthFunction = plume::RenderComparisonFunction::ALWAYS;
      desc.stencilEnabled = false;
    } else {
      desc.renderTargetCount = 1;
      desc.renderTargetFormat[0] = from->format;
      desc.renderTargetBlend[0] = plume::RenderBlendDesc::Copy();
      desc.depthTargetFormat = plume::RenderFormat::UNKNOWN;
    }
    *pipeline = s.device->createGraphicsPipeline(desc);
    if (!*pipeline)
      return false;
    (*pipeline)->setName("tw2 small draws copy");
  }
  HostSurface *colors[1] = {to};
  plume::RenderFramebuffer *framebuffer = from->depth ? GetFramebufferLocked(nullptr, 0, to) : GetFramebufferLocked(colors, 1, nullptr);
  const uint32_t slot = SurfaceSampleSlotLocked(from);
  if (!framebuffer || slot == kInvalidDescriptor)
    return false;
  plume::RenderCommandList *cmd = s.command_list;
  TransitionSurfaceLocked(from, plume::RenderTextureLayout::SHADER_READ);
  TransitionSurfaceLocked(to, to->depth ? plume::RenderTextureLayout::DEPTH_WRITE : plume::RenderTextureLayout::COLOR_WRITE);
  cmd->setFramebuffer(framebuffer);
  cmd->setViewports(plume::RenderViewport(0.0f, 0.0f, float(to->scale.Size(to->width)), float(to->scale.Size(to->height))));
  cmd->setGraphicsPipelineLayout(s.utility_layout.get());
  cmd->setPipeline(pipeline->get());
  cmd->setGraphicsDescriptorSet(s.texture_set.get(), 0);
  cmd->setGraphicsDescriptorSet(s.sampler_set.get(), 1);
  UtilityPush push{};
  push.scale[0] = 1.0f;
  push.scale[1] = 1.0f;
  push.texture_index = slot;
  push.sampler_index = kPointClampSamplerSlot;
  if (from->depth) {
    push.param0 = 1.0f;
    push.param1 = 1.0f;
  }
  cmd->setGraphicsPushConstants(0, &push, 0, sizeof(push));
  OcclusionQueriesExcludeBeginLocked();
  for (const plume::RenderRect &r : rects) {
    cmd->setScissors(r);
    cmd->drawInstanced(3, 1, 0, 0);
  }
  OcclusionQueriesExcludeEndLocked();
  g_bound.framebuffer = nullptr;
  g_bound.pipeline = nullptr;
  g_bound.layout = false;
  g_bound.viewport_set = false;
  return true;
}

// The rectangle the draw can touch, in host pixels: 1 it is, 0 nothing (behind the camera, off the target, or all its triangles face away), -1 not known.
int SmallRectLocked(const GuestDevice &device, const DrawCall &call, const ShaderRecord &vs, const u32 *shader_strides, const FloatConstants &constants,
                    const VertexDeclarationRecord &declaration, const Targets &t, plume::RenderRect &out) {
  constexpr u32 kMaxIndices = 768;
  if (call.primitive != 4 || !call.indexed || call.tessellation || call.up_vertices || call.up_indices || call.count % 3 || !call.count ||
      call.count > kMaxIndices)
    return -1;
  const ViewportState v = ComputeViewport(device, t);
  if (v.screen_space || !(float(device.dev().m_ValuesPacket.VportYScale) < 0.0f) || !(v.viewport.width > 0.0f) || !(v.viewport.height > 0.0f))
    return -1;
  // The positions and the indices, as the draw reads them.
  const GuestVertexElement *position = nullptr;
  for (const GuestVertexElement &e : declaration.elements)
    if (e.Usage == 0 && e.UsageIndex == 0) {
      position = &e;
      break;
    }
  const DeclType type = position ? DeclType::Decode(u32(position->Type)) : DeclType{};
  if (!position || type.format != 26 || type.is_signed || type.is_integer || u32(position->Stream) >= d3d::kMaxStreams)  // 16_16_16_16, 0 to 1
    return -1;
  const StreamSource src = GetStreamSource(device, call, vs, shader_strides, u32(position->Stream));
  const u32 offset = u32(position->Offset);
  if (!src.data || src.endian != 2 || src.stride < offset + 8)
    return -1;
  const auto *ib = GuestPtr<const d3d::IndexBuffer>(device.Indices());
  if (!ib || (u32(ib->resource.Common) & d3d::kIndexBufferCommon32Bit) || d3d::IndexBufferEndian(u32(ib->resource.Common)) != 1)
    return -1;
  const u8 *indices = AddressPtr(ib->Address);
  if (!indices)
    return -1;
  indices += size_t(call.start_index) * 2;
  float c[9][4];
  constexpr u32 kRegisters[9] = {48, 49, 0, 1, 2, 4, 5, 6, 7};
  for (u32 i = 0; i < 9; ++i)
    for (u32 k = 0; k < 4; ++k) {
      u32 word;
      std::memcpy(&word, constants.Register(kRegisters[i]) + 4 * k, 4);
      c[i][k] = std::bit_cast<float>(__builtin_bswap32(word));
      if (!std::isfinite(c[i][k]))
        return -1;
    }
  struct Clip {
    float x, y, w;
  };
  const auto vertex = [&](u32 index, Clip &o) {
    const int64_t at = int64_t(index) + call.base_vertex;
    if (at < 0 || at >= int64_t(src.vertex_count))
      return false;
    u32 words[2];
    std::memcpy(words, src.data + size_t(at) * src.stride + offset, 8);
    float raw[4], p[4], m[4];
    for (u32 k = 0; k < 4; ++k)
      raw[k] = float((__builtin_bswap32(words[k / 2]) >> (k % 2 * 16)) & 0xFFFFu) / 65535.0f;
    for (u32 k = 0; k < 3; ++k) {
      const u8 sw = type.swizzle[k];
      if (sw > 5)
        return false;
      p[k] = (sw < 4 ? raw[sw] : sw == 5 ? 1.0f : 0.0f) * c[0][k] + c[1][k];
    }
    p[3] = m[3] = 1.0f;
    const auto dot = [](const float *a, const float *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]; };
    for (u32 k = 0; k < 3; ++k)
      m[k] = dot(c[2 + k], p);
    o = {dot(c[5], m), dot(c[6], m), dot(c[8], m)};
    return true;
  };
  const u32 mode = u32(device.dev().m_ControlPacket.ModeControl);
  const bool cull_front = (mode & 1u) != 0, cull_back = (mode & 2u) != 0, clockwise_front = (mode & 4u) != 0;
  float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
  for (u32 i = 0; i < call.count; i += 3) {
    // The triangle clipped to w > 0 and the view's four sides.
    Clip poly[12];
    u32 n = 3;
    for (u32 k = 0; k < 3; ++k) {
      uint16_t index;
      std::memcpy(&index, indices + size_t(i + k) * 2, 2);
      if (!vertex(__builtin_bswap16(index), poly[k]))
        return -1;
    }
    for (u32 plane = 0; plane < 5 && n; ++plane) {
      const auto side = [plane](const Clip &a) {
        return plane == 0 ? a.w - 1e-4f : plane == 1 ? a.w + a.x : plane == 2 ? a.w - a.x : plane == 3 ? a.w + a.y : a.w - a.y;
      };
      Clip kept[12];
      u32 m = 0;
      for (u32 k = 0; k < n; ++k) {
        const Clip &a = poly[k], &b = poly[(k + 1) % n];
        const float da = side(a), db = side(b);
        if (da >= 0.0f)
          kept[m++] = a;
        if ((da >= 0.0f) != (db >= 0.0f)) {
          const float f = da / (da - db);
          kept[m++] = {a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f, a.w + (b.w - a.w) * f};
        }
      }
      n = m;
      std::copy(kept, kept + m, poly);
    }
    if (n < 3)
      continue;
    float px[12], py[12], area = 0.0f;
    for (u32 k = 0; k < n; ++k) {
      px[k] = v.viewport.x + (poly[k].x / poly[k].w * 0.5f + 0.5f) * v.viewport.width;
      py[k] = v.viewport.y + (0.5f - poly[k].y / poly[k].w * 0.5f) * v.viewport.height;
    }
    for (u32 k = 0; k < n; ++k)
      area += px[k] * py[(k + 1) % n] - px[(k + 1) % n] * py[k];
    // (Rows go down: a positive area is clockwise. One of next to no area is not told from its other side.)
    if (std::abs(area) > 1.0f) {
      const bool front = (area > 0.0f) == clockwise_front;
      if (front ? cull_front : cull_back)
        continue;
    }
    for (u32 k = 0; k < n; ++k)
      x0 = std::min(x0, px[k]), x1 = std::max(x1, px[k]), y0 = std::min(y0, py[k]), y1 = std::max(y1, py[k]);
  }
  if (!(x1 >= x0) || !(y1 >= y0))
    return 0;
  const HostSurface *c0 = t.colors[0];
  out.left = std::max({int32_t(std::floor(x0)) - 2, int32_t(v.scissor.left), 0});
  out.right = std::min({int32_t(std::ceil(x1)) + 2, int32_t(v.scissor.right), int32_t(c0->scale.Size(c0->width))});
  out.top = std::max({int32_t(std::floor(y0)) - 2, int32_t(v.scissor.top), 0});
  out.bottom = std::min({int32_t(std::ceil(y1)) + 2, int32_t(v.scissor.bottom), int32_t(c0->scale.Size(c0->height))});
  return out.right > out.left && out.bottom > out.top ? 1 : 0;
}

// The scratch of the target's size and format, with the target's picture in 'r'.
bool SmallSideLocked(SmallDraws::Side &side, HostSurface *target, const plume::RenderRect &r) {
  HostSurface &x = side.scratch;
  if (!x.texture || x.width != target->width || x.height != target->height || !(x.scale == target->scale) || x.format != target->format) {
    DepthImage old;
    if (x.texture) {
      SwapDepthImageLocked(x, old);
      RetireDepthImageLocked(old);
    }
    DepthImage made;
    if (!MakeDepthImageLocked(*target, made))
      return false;
    x.width = target->width, x.height = target->height, x.scale = target->scale;
    x.depth = target->depth, x.format = target->format, x.samples = target->samples;
    x.size_word = target->size_word, x.info_word = target->info_word;
    SwapDepthImageLocked(x, made);
  }
  x.format_word = target->format_word;
  if (side.target != target) {
    side.target = target;
    side.generation = target->generation;
    side.rects.clear();
  }
  std::vector<plume::RenderRect> missing;
  SmallMissing(r, side.rects, 0, missing);
  if (!SmallCopyLocked(target, &x, missing))
    return false;
  side.rects.insert(side.rects.end(), missing.begin(), missing.end());
  return true;
}
// A large mesh whose pixel shader reads the two destinations at its own pixel alone, and that nothing reads after it: they get its rectangle, not all of
// the picture. False: nothing done.
bool SmallPartsLocked(const Targets &t, const plume::RenderRect &r) {
  if (!(t.colors[0]->scale == RenderScale{}) || !LookAheadOn())
    return false;
  for (const SmallDraws::Side *side : {&g_small.colour, &g_small.depth})
    if (side->target)
      for (const plume::RenderRect &h : side->rects)
        if (SmallOverlap(r, h))
          return false;  // it reads what a mesh before it covers as it was
  std::vector<HostTexture *> holders;
  for (HostTexture *d : g_handed)
    if (d->handed_from == t.colors[0] || d->handed_from == t.depth) {
      const HostSurface *from = d->handed_from;
      uint64_t ahead = 1;
      if (from->generation != d->handed_generation || (from->depth ? DepthStamp(from) : from->writes) != d->handed_writes ||
          d->last_src[0] != 0 && from->depth || d->last_src[1] != 0 && from->depth || !(d->desc[1] >> 12) ||
          LookAheadScanLocked(*d, d->desc[1] >> 12, ahead) != 1)
        return false;
      holders.push_back(d);
    }
  for (HostTexture *d : holders) {
    HostSurface *from = d->handed_from;
    UnhandLocked(*d);
    d->held_current = false;
    d->resolve_signature = 0;
    ++g_texture_epoch;
    if (from->depth) {
      ResolveDepth(from, d, ClearRect{r.left, r.top, r.right, r.bottom}, r.left, r.top, false, d->last_sample);
    } else {
      DrawResolveCopy(from, d, r, uint32_t(r.left), uint32_t(r.top), -1, 0);
      TransitionTextureLocked(d, plume::RenderTextureLayout::SHADER_READ);
    }
  }
  ++g_small.parts;
  return true;
}
}  // namespace

// The vertex shaders whose meshes this is for: the water's (with its texture coordinates) and the haze's.
bool SmallDrawVs(uint64_t hash) { return hash == 0xD2032AE126EA9459ull || hash == 0x807F60487036FD5Aull; }

// Before the draw's textures are bound. 1: 't' has the scratch targets now; -1: the draw touches no pixel; 0: as every draw.
int SmallDrawStartLocked(const GuestDevice &device, const DrawCall &call, const ShaderRecord &vs, const u32 *shader_strides, const FloatConstants &constants, const VertexDeclarationRecord &declaration, uint64_t ps, Targets &t) {
  if (t.color_count != 1 || !t.colors[0] || !t.depth || t.stand_in || t.colors[0]->samples != plume::RenderSampleCount::COUNT_1 ||
      t.colors[0]->format != plume::RenderFormat::R16G16B16A16_FLOAT || t.depth->width != t.colors[0]->width ||
      t.depth->height != t.colors[0]->height || !(t.depth->scale == t.colors[0]->scale) || MotionMode() != 0)
    return 0;
  const u32 dc = u32(device.dev().m_ControlPacket.DepthControl);
  const bool writes_depth = (dc & 2u) && (dc & 4u);
  const bool colour = t.colors[0]->handed || g_small.colour.target == t.colors[0];
  const bool depth = writes_depth && (t.depth->handed || g_small.depth.target == t.depth);
  if ((dc & 1u) || !(dc & 2u) || (!colour && !depth))
    return 0;
  plume::RenderRect r;
  const int known = SmallRectLocked(device, call, vs, shader_strides, constants, declaration, t, r);
  if (known == 0) {
    ++g_small.skipped;
    return -1;
  }
  const int64_t area = known > 0 ? int64_t(r.right - r.left) * (r.bottom - r.top) : 0;
  if (known < 0 || area * 4 > int64_t(t.colors[0]->scale.Size(t.colors[0]->width)) * t.colors[0]->scale.Size(t.colors[0]->height)) {
    constexpr uint64_t kHazePs = 0x9EE66157384CA9BAull;
    if (known < 0 || ps != kHazePs || !SmallPartsLocked(t, r))
      ++g_small.large;
    return 0;
  }
  // A depth that can change while its image is shared: both sides or none.
  if (colour && !SmallSideLocked(g_small.colour, t.colors[0], r))
    return 0;
  if (depth && !SmallSideLocked(g_small.depth, t.depth, r))
    return 0;
  if (colour)
    t.colors[0] = &g_small.colour.scratch;
  if (depth)
    t.depth = &g_small.depth.scratch;
  t.stand_in = true;  // nothing after it takes over what this draw bound
  ++g_small.drawn;
  return 1;
}

// Something else is about to write or read 'surface', or a resolve of it into 'covered' (whose old content is dead) comes: a destination that still
// holds its picture of before gets it, then the rectangles drawn go into the target. 'dead': all of the target is about to be overwritten.
void SmallDrawEndLocked(HostSurface *surface, u32 covered, bool dead) {
  SmallDraws::Side *side = !surface ? nullptr : g_small.colour.target == surface ? &g_small.colour
                                                 : g_small.depth.target == surface ? &g_small.depth : nullptr;
  if (!side)
    return;
  const bool same = surface->texture && surface->generation == side->generation;
  side->target = nullptr;
  if (dead || !same || !Video::EnsureCommandListLocked()) {
    side->rects.clear();
    return;
  }
  std::vector<HostTexture *> holders;
  for (HostTexture *d : g_handed)
    if (d->handed_from == surface)
      holders.push_back(d);
  for (HostTexture *d : holders) {
    if (covered && d->guest_va == covered) {
      UnhandLocked(*d);
      d->held_current = false;
      ++g_texture_epoch;
      continue;
    }
    if (LookAheadDeadLocked(*d))
      continue;
    g_colour_mat_why = 13;
    MaterialiseLocked(*d, false);
    g_colour_mat_why = 0;
  }
  if (!SmallCopyLocked(&side->scratch, surface, side->rects)) {
    static bool logged = false;
    if (!logged) {
      logged = true;
      RGPU_ERROR("[small draws] the rectangles could not be put back into target {:08X}", surface->guest_va);
    }
  }
  side->rects.clear();
  ++surface->writes;
  ++g_small.ended;
}
bool SmallDrawsActive() { return g_small.colour.target || g_small.depth.target; }
void SmallDrawFrameLocked() {
  SmallDrawEndLocked(g_small.colour.target, 0, false);
  SmallDrawEndLocked(g_small.depth.target, 0, false);
  static uint32_t frames = 0;
  if (REXCVAR_GET(log_native_draws) && ++frames % 300 == 0) {
    RGPU_INFO("[small draws] 300 frames: {} drawn beside the scene, {} that touch no pixel left out, {} too large or not known, {} with their part copied; "
              "put back {} times", g_small.drawn, g_small.skipped, g_small.large, g_small.parts, g_small.ended);
    g_small.parts = g_small.drawn = g_small.skipped = g_small.large = g_small.ended = 0;
  }
}
