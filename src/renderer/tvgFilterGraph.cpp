/*
 * Copyright (c) 2026 ThorVG project. All rights reserved.
 * SPDX-License-Identifier: MIT
 */
#include "tvgCommon.h"
#include "tvgFilterMath.h"
#include <cmath>
#include <cstring>
#include <new>

namespace tvg
{
namespace
{
constexpr uint32_t MaxOps = 256, MaxRefs = 1024;
constexpr uintptr_t PointerMax = uintptr_t(-1);
constexpr uint32_t Graphic = FilterGraph::SourceGraphic, Alpha = FilterGraph::SourceAlpha;

bool finite(float v)
{
    return std::isfinite(v);
}
bool regionValid(const FilterRegion& r)
{
    return finite(r.left) && finite(r.top) && finite(r.right) && finite(r.bottom)
        && fabsf(r.left) <= 1.0e12f && fabsf(r.top) <= 1.0e12f
        && fabsf(r.right) <= 1.0e12f && fabsf(r.bottom) <= 1.0e12f
        && r.left <= r.right && r.top <= r.bottom;
}
bool sameRegion(const FilterRegion& a, const FilterRegion& b)
{
    return a.left == b.left && a.top == b.top && a.right == b.right && a.bottom == b.bottom;
}
uint32_t channel(uint32_t p, uint32_t c)
{
    return (p >> (c * 8)) & 255;
}
uint32_t attenuate(uint32_t p, uint32_t a)
{
    uint32_t out = 0;
    for (uint32_t c = 0; c < 4; ++c)
        out |= ((channel(p, c) * a + 127) / 255) << (c * 8);
    return out;
}
uint32_t over(uint32_t s, uint32_t d)
{
    uint32_t out = 0, inverse = 255 - channel(s, 3);
    for (uint32_t c = 0; c < 4; ++c)
        out |= (channel(s, c) + (channel(d, c) * inverse + 127) / 255) << (c * 8);
    return out;
}
uint32_t premultiply(uint32_t p)
{
    return attenuate(p & 0xffffff, p >> 24) | (p & 0xff000000);
}
uint32_t coverage(const FilterRegion& r, uint32_t x, uint32_t y)
{
    float a = fmaxf(0, fminf(float(x + 1), r.right) - fmaxf(float(x), r.left))
        * fmaxf(0, fminf(float(y + 1), r.bottom) - fmaxf(float(y), r.top));
    return filtermath::roundPositive(a * 255);
}

struct Scratch
{
    uint64_t limit, work, used = 0;
    FilterResult result = FilterResult::Success;
    FilterStats stats;
    explicit Scratch(const FilterOptions& o) : limit(o.scratchLimit), work(o.workLimit) {}
    bool spend(uint64_t n)
    {
        if (n > work) {
            result = FilterResult::Limit;
            return false;
        }
        work -= n;
        stats.workUsed += n;
        return true;
    }
    void* allocate(uint64_t n)
    {
        if (result != FilterResult::Success) return nullptr;
        if (n > limit - used || n > SIZE_MAX) {
            result = FilterResult::Limit;
            return nullptr;
        }
        auto* p = tvg::malloc(size_t(n ? n : 1));
        if (!p) {
            result = FilterResult::FailedAllocation;
            return nullptr;
        }
        used += n;
        if (used > stats.scratchPeak) stats.scratchPeak = used;
        return p;
    }
    void release(void* p, uint64_t n)
    {
        if (p) {
            tvg::free(p);
            used -= n;
        }
    }
};
struct Allocation
{
    Scratch& owner;
    void* data;
    uint64_t bytes;
    Allocation(Scratch& s, uint64_t n)
        : owner(s)
        , data(n ? s.allocate(n) : nullptr)
        , bytes(n) { }
    ~Allocation() { owner.release(data, bytes); }
    Allocation(const Allocation&) = delete;
};
struct View
{
    const void* data = nullptr;
    uint32_t width = 0, stride = 0;
    bool bytePlane = false, alphaOnly = false;
    int32_t slot = -1;
    uint32_t pixel(size_t i) const
    {
        size_t at = stride == width ? i : i / width * stride + i % width;
        if (bytePlane) return uint32_t(static_cast<const uint8_t*>(data)[at]) << 24;
        uint32_t p = static_cast<const uint32_t*>(data)[at];
        return alphaOnly ? p & 0xff000000 : p;
    }
};
struct Slot
{
    void* data;
    uint64_t bytes;
    bool active;
};
struct Pool
{
    Scratch& owner;
    Slot* slots;
    uint32_t count;
    Pool(Scratch& s, uint32_t n) : owner(s), slots(static_cast<Slot*>(s.allocate(uint64_t(n) * sizeof(Slot)))), count(n)
    {
        if (slots) memset(slots, 0, size_t(count) * sizeof(Slot));
    }
    ~Pool()
    {
        if (!slots) return;
        for (uint32_t i = 0; i < count; ++i)
            owner.release(slots[i].data, slots[i].bytes);
        owner.release(slots, uint64_t(count) * sizeof(Slot));
    }
    int32_t take(uint64_t bytes)
    {
        if (!slots) return -1;
        for (uint32_t i = 0; i < count; ++i)
            if (!slots[i].active && slots[i].data && slots[i].bytes >= bytes) {
                slots[i].active = true;
                ++owner.stats.reusedSurfaces;
                return int32_t(i);
            }
        for (uint32_t i = 0; i < count; ++i)
            if (!slots[i].active) {
                owner.release(slots[i].data, slots[i].bytes);
                slots[i].data = nullptr;
                slots[i].bytes = 0;
                slots[i].data = owner.allocate(bytes);
                if (!slots[i].data) return -1;
                slots[i].bytes = bytes;
                slots[i].active = true;
                return int32_t(i);
            }
        owner.result = FilterResult::Limit;
        return -1;
    }
    void drop(int32_t slot)
    {
        if (slot >= 0) slots[slot].active = false;
    }
};
void put(const View& v, size_t i, uint32_t p)
{
    if (v.bytePlane) static_cast<uint8_t*>(const_cast<void*>(v.data))[i] = uint8_t(p >> 24);
    else static_cast<uint32_t*>(const_cast<void*>(v.data))[i] = p;
}
bool crop(Scratch& s, const View& v, const FilterRegion& r, uint32_t height)
{
    if (!s.spend(uint64_t(v.width) * height)) return false;
    for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < v.width; ++x) {
            size_t i = size_t(y) * v.width + x;
            put(v, i, attenuate(v.pixel(i), coverage(r, x, y)));
        }
    return true;
}
bool blur(Scratch& s, const View& out, const View& in, float sigma, bool horizontal, uint32_t height,
    const float* cachedWeights) {
    uint64_t count = uint64_t(out.width) * height;
    if (sigma < 0.0001f) {
        if (!s.spend(count)) return false;
        for (size_t i = 0; i < count; ++i)
            put(out, i, in.pixel(i));
        return true;
    }
    uint32_t radius = uint32_t(ceilf(sigma * 3)), taps = radius * 2 + 1;
    if (!s.spend(count * taps * (out.bytePlane ? 1 : 4) + taps * 2)) return false;
    Allocation memory(s, cachedWeights ? 0 : uint64_t(taps) * sizeof(float));
    if (!cachedWeights && !memory.data)
        return false;
    auto* weights = static_cast<float*>(memory.data);
    if (!cachedWeights) {
        float total = 0;
        for (int k = -int(radius); k <= int(radius); ++k) {
            float w = expf(-float(k * k) / (2 * sigma * sigma));
            weights[k + radius] = w;
            total += w;
        }
        for (uint32_t k = 0; k < taps; ++k)
            weights[k] /= total;
    }
    const float* kernel = cachedWeights ? cachedWeights : weights;
    for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < out.width; ++x) {
            uint32_t pixel = 0;
            for (uint32_t c = out.bytePlane ? 3 : 0; c < 4; ++c) {
                float sum = 0;
                for (int k = -int(radius); k <= int(radius); ++k) {
                    int xx = int(x) + (horizontal ? k : 0), yy = int(y) + (horizontal ? 0 : k);
                    if (xx >= 0 && yy >= 0 && xx < int(out.width) && yy < int(height))
                        sum += channel(in.pixel(size_t(yy) * out.width + xx), c) * kernel[k + radius];
                }
                pixel |= filtermath::roundPositive(sum) << (c * 8);
            }
            put(out, size_t(y) * out.width + x, pixel);
        }
    return true;
}
bool surfaceValid(const void* data, uint32_t w, uint32_t h, uint32_t stride, uint64_t capacity)
{
    return data && (reinterpret_cast<uintptr_t>(data) % alignof(uint32_t) == 0)
        && w && h && w <= 2048 && h <= 2048 && stride >= w
        && uint64_t(stride) * h <= capacity && capacity <= SIZE_MAX / sizeof(uint32_t)
        && reinterpret_cast<uintptr_t>(data) <= PointerMax - capacity * sizeof(uint32_t);
}
bool overlaps(const void* a, uint64_t aBytes, const void* b, uint64_t bBytes)
{
    auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    if (!aBytes || !bBytes) return false;
    if (x > PointerMax - aBytes || y > PointerMax - bBytes) return true;
    return x < y + bBytes && y < x + aBytes;
}
bool shadowChain(const FilterPrimitive* p, uint32_t n, const uint32_t* refs,
                 uint32_t output, const FilterRegion& region)
{
    if (n != 5 || output != 4 || p[0].op != FilterOp::GaussianBlur || p[0].input != Alpha
        || p[0].x < 0.0001f || p[0].x != p[0].y
        || p[1].op != FilterOp::Offset || p[1].input != 0 || p[1].x != 0
        || p[2].op != FilterOp::Flood || p[3].op != FilterOp::CompositeIn
        || p[3].input != 2 || p[3].input2 != 1 || p[4].op != FilterOp::Merge
        || p[4].mergeCount != 2 || refs[p[4].mergeFirst] != 3 || refs[p[4].mergeFirst + 1] != Graphic)
        return false;
    for (uint32_t i = 0; i < 5; ++i)
        if (!sameRegion(p[i].region, region)) return false;
    return true;
}
// A rectangular region has at most three distinct rows of coverage.
// Store only the first, last and one interior row, in that order. Never
// quantize X or Y separately: both fractional edges share one rounding.
struct ShadowCoverage {
    int left, right, top, bottom;

    ShadowCoverage(const FilterRegion& r, int width, int height)
        : left(int(fminf(float(width), fmaxf(0, r.left))))
        , right(int(ceilf(fminf(float(width), fmaxf(0, r.right)))))
        , top(int(fminf(float(height), fmaxf(0, r.top))))
        , bottom(int(ceilf(fminf(float(height), fmaxf(0, r.bottom))))) { }

    int rows() const { return bottom - top < 3 ? bottom - top : 3; }
    int row(int y) const { return y == top ? 0 : (y == bottom - 1 ? 1 : 2); }

    void fill(uint8_t* table, int width, const FilterRegion& r) const {
        const int samples[] = { top, bottom - 1, top + 1 };
        for (int line = 0; line < rows(); ++line) {
            auto* p = table + line * width;
            const int y = samples[line];
            // Use the original expression at edges, even for one-pixel spans.
            p[left] = uint8_t(coverage(r, left, y));
            p[right - 1] = uint8_t(coverage(r, right - 1, y));
            if (right - left > 2)
                memset(p + left + 1, coverage(r, left + 1, y), size_t(right - left - 2));
        }
    }
};

bool shadow(Scratch& s, const FilterSource& source, uint32_t* destination, const FilterPrimitive* ops,
    const FilterRegion& region, const float* cachedWeights) {
    const int width = int(source.width), height = int(source.height);
    const uint64_t count = uint64_t(width) * height;
    const int radius = int(ceilf(ops[0].x * 3));
    const auto* weights = cachedWeights;
    const uint32_t taps = uint32_t(radius * 2 + 1);
    // Keep the original worst-case work reservation, independent of content.
    if (!s.spend(count * (uint64_t(8) * taps + 64) + taps * 2)) return false;
    const ShadowCoverage clip(region, width, height);
    memset(destination, 0, size_t(count) * sizeof(uint32_t));
    if (clip.left >= clip.right || clip.top >= clip.bottom || region.left == region.right
        || region.top == region.bottom)
        return true;
    Allocation planes(s, count * 2 + uint64_t(clip.rows()) * width);
    if (!planes.data)
        return false;
    auto* alpha = static_cast<uint8_t*>(planes.data);
    auto* temporary = alpha + count;
    auto* cover = temporary + count;

    // Include every nonzero source word to retain the unshifted merge even
    // for a caller with noncanonical RGB in a transparent pixel.
    int left = width, right = 0, top = height, bottom = 0;
    for (int y = 0; y < height; ++y) {
        const auto* src = source.data + size_t(y) * source.stride;
        auto* a = alpha + y * width;
        int first = width, last = 0;
        for (int x = 0; x < width; ++x) {
            a[x] = uint8_t(src[x] >> 24);
            if (src[x]) {
                if (x < first)
                    first = x;
                last = x + 1;
            }
        }
        if (!last)
            continue;
        if (first < left)
            left = first;
        if (last > right)
            right = last;
        if (y < top)
            top = y;
        bottom = y + 1;
    }
    if (!bottom)
        return true;
    // The chain guard guarantees dx == 0. Keep source samples from outside
    // the filter region: blur is cropped only after the vertical pass.
    const int x0 = left - radius > clip.left ? left - radius : clip.left;
    const int x1 = right + radius < clip.right ? right + radius : clip.right;
    const int y0 = top - radius > clip.top ? top - radius : clip.top;
    const int y1 = bottom + radius < clip.bottom ? bottom + radius : clip.bottom;
    if (x0 >= x1)
        return true;
    clip.fill(cover, width, region);

    // Skip only known zeros. Retain the original normalized weights, tap
    // order, and intermediate byte rounding. No skipped cell is sampled.
    for (int y = top; y < bottom; ++y) {
        const auto* in = alpha + y * width;
        auto* out = temporary + y * width;
        for (int x = x0; x < x1; ++x) {
            const int first = x - radius < left ? left - x : -radius;
            const int last = x + radius >= right ? right - x - 1 : radius;
            float sum = 0;
            for (int k = first; k <= last; ++k)
                sum += in[x + k] * weights[k + radius];
            out[x] = uint8_t(filtermath::roundPositive(sum));
        }
    }
    for (int y = y0; y < y1; ++y) {
        const auto* row = cover + clip.row(y) * width;
        const int first = y - radius < top ? top - y : -radius;
        const int last = y + radius >= bottom ? bottom - y - 1 : radius;
        auto* out = alpha + y * width;
        for (int x = x0; x < x1; ++x) {
            float sum = 0;
            for (int k = first; k <= last; ++k)
                sum += temporary[(y + k) * width + x] * weights[k + radius];
            const uint32_t a = filtermath::roundPositive(sum);
            out[x] = uint8_t((a * row[x] + 127) / 255);
        }
    }

    const float dy = ops[1].y;
    const uint32_t ink = premultiply(ops[2].rgba);
    for (int y = clip.top; y < clip.bottom; ++y) {
        float fy = float(y) - dy;
        const int iy = int(floorf(fy));
        fy -= iy;
        // Test the actual two interpolation rows, including fractional dy.
        // The source must still be merged if both shadow samples are absent.
        const auto* a0 = iy >= y0 && iy < y1 ? alpha + iy * width : nullptr;
        const auto* a1 = iy + 1 >= y0 && iy + 1 < y1 ? alpha + (iy + 1) * width : nullptr;
        if (!a0 && !a1 && (y < top || y >= bottom))
            continue;
        const auto* row = cover + clip.row(y) * width;
        const auto* src = source.data + size_t(y) * source.stride;
        auto* dst = destination + y * width;
        for (int x = x0; x < x1; ++x) {
            const uint32_t c = row[x];
            if (!c)
                continue;
            float a = 0;
            if (a0)
                a += a0[x] * (1 - fy);
            if (a1)
                a += a1[x] * fy;
            const uint32_t opacity = filtermath::roundPositive(a);
            // Attenuation by 255 is the identity for every byte.
            if (c == 255) {
                dst[x] = over(src[x], attenuate(ink, opacity));
                continue;
            }
            const uint32_t mask = (opacity * c + 127) / 255;
            const uint32_t cast = attenuate(attenuate(attenuate(ink, c), mask), c);
            dst[x] = attenuate(attenuate(over(src[x], cast), c), c);
        }
    }
    return true;
}
}  // namespace

struct FilterGraph::Impl
{
    FilterPrimitive* ops;
    uint32_t* refs;
    uint32_t* uses;
    uint32_t count = 0, refCount, output;
    float** kernels = nullptr;
    uint64_t storage = 0;
    FilterRegion region;
    ~Impl()
    {
        if (kernels) {
            for (uint32_t i = 0; i < count * 2; ++i)
                if (!(i & 1) || kernels[i] != kernels[i - 1])
                    tvg::free(kernels[i]);
            tvg::free(kernels);
        }
        tvg::free(ops);
        tvg::free(refs);
        tvg::free(uses);
    }
    static void operator delete(void* p) noexcept { tvg::free(p); }
};
FilterGraph::FilterGraph() noexcept : impl(nullptr) {}
FilterGraph::~FilterGraph()
{
    delete impl;
}
void FilterGraph::operator delete(void* p) noexcept
{
    tvg::free(p);
}
FilterGraph* FilterGraph::gen() noexcept
{
    auto* p = tvg::malloc(sizeof(FilterGraph));
    return p ? new (p) FilterGraph() : nullptr;
}
uint64_t FilterGraph::storageBytes() const noexcept { return impl ? impl->storage : 0; }
FilterResult FilterGraph::configure(const FilterGraphDesc& descriptor, uint64_t storageLimit) noexcept {
    const FilterGraphDesc d = descriptor;
    if (!d.count || d.count > MaxOps || !d.primitives || d.mergeCount > MaxRefs
        || (d.mergeCount && !d.mergeInputs) || d.output >= d.count || !regionValid(d.region))
        return FilterResult::InvalidArguments;
    uint64_t needed = sizeof(Impl)
        + uint64_t(d.count) * (sizeof(FilterPrimitive) + sizeof(uint32_t) + sizeof(float*) * 2)
        + uint64_t(d.mergeCount ? d.mergeCount : 1) * sizeof(uint32_t);
    if (needed > storageLimit || storageBytes() > storageLimit - needed)
        return FilterResult::Limit;
    // Allocate and copy before replacing the previous immutable configured state.
    auto* memory = tvg::malloc(sizeof(Impl));
    if (!memory) return FilterResult::FailedAllocation;
    auto* candidate = new (memory) Impl;
    candidate->count = d.count;
    candidate->storage = needed;
    candidate->kernels = tvg::calloc<float*>(d.count * 2, sizeof(float*));
    candidate->ops = tvg::malloc<FilterPrimitive>(size_t(d.count) * sizeof(FilterPrimitive));
    candidate->refs = tvg::malloc<uint32_t>(size_t(d.mergeCount ? d.mergeCount : 1) * sizeof(uint32_t));
    candidate->uses = tvg::calloc<uint32_t>(d.count, sizeof(uint32_t));
    if (!candidate->kernels || !candidate->ops || !candidate->refs || !candidate->uses) {
        delete candidate;
        return FilterResult::FailedAllocation;
    }
    memcpy(candidate->ops, d.primitives, size_t(d.count) * sizeof(FilterPrimitive));
    if (d.mergeCount) memcpy(candidate->refs, d.mergeInputs, size_t(d.mergeCount) * sizeof(uint32_t));
    candidate->count = d.count;
    candidate->refCount = d.mergeCount;
    candidate->output = d.output;
    candidate->region = d.region;
    // Validate the owned snapshot; execution never depends on mutable caller metadata.
    auto validInput = [](uint32_t id, uint32_t op) {
        return id == Graphic || id == Alpha || id < op;
    };
    for (uint32_t i = 0; i < d.count; ++i) {
        const auto& p = candidate->ops[i];
        if (!regionValid(p.region)) {
            delete candidate;
            return FilterResult::InvalidArguments;
        }
        switch (p.op) {
            case FilterOp::GaussianBlur:
                if (!validInput(p.input, i) || !finite(p.x) || !finite(p.y)
                    || p.x < 0 || p.y < 0 || p.x > 128 || p.y > 128) {
                    delete candidate;
                    return FilterResult::InvalidArguments;
                }
                break;
            case FilterOp::Offset:
                if (!validInput(p.input, i) || !finite(p.x) || !finite(p.y)
                    || fabsf(p.x) > 32768 || fabsf(p.y) > 32768) {
                    delete candidate;
                    return FilterResult::InvalidArguments;
                }
                break;
            case FilterOp::Flood: break;
            case FilterOp::CompositeIn:
                if (!validInput(p.input, i) || !validInput(p.input2, i)) {
                    delete candidate;
                    return FilterResult::InvalidArguments;
                }
                break;
            case FilterOp::Merge:
                if (p.mergeFirst > d.mergeCount || p.mergeCount > d.mergeCount - p.mergeFirst) {
                    delete candidate;
                    return FilterResult::InvalidArguments;
                }
                for (uint32_t j = 0; j < p.mergeCount; ++j)
                    if (!validInput(candidate->refs[p.mergeFirst + j], i)) {
                        delete candidate;
                        return FilterResult::InvalidArguments;
                    }
                break;
            default: {
                delete candidate;
                return FilterResult::NonSupport;
            }
        }
    }
    auto use = [&](uint32_t id) {
        if (id < d.count) ++candidate->uses[id];
    };
    for (uint32_t i = 0; i < d.count; ++i) {
        const auto& p = candidate->ops[i];
        if (p.op == FilterOp::GaussianBlur || p.op == FilterOp::Offset || p.op == FilterOp::CompositeIn) use(p.input);
        if (p.op == FilterOp::CompositeIn) use(p.input2);
        if (p.op == FilterOp::Merge)
            for (uint32_t j = 0; j < p.mergeCount; ++j)
                use(candidate->refs[p.mergeFirst + j]);
    }
    use(d.output);
    // Size kernels from the validated owned snapshot, never caller metadata.
    for (uint32_t i = 0; i < d.count; ++i)
        if (candidate->ops[i].op == FilterOp::GaussianBlur)
            for (uint32_t axis = 0; axis < 2; ++axis) {
                const float sigma = axis ? candidate->ops[i].y : candidate->ops[i].x;
                if (sigma >= 0.0001f && (!axis || sigma != candidate->ops[i].x))
                    needed += uint64_t(2 * uint32_t(ceilf(sigma * 3)) + 1) * sizeof(float);
            }
    if (needed > storageLimit || storageBytes() > storageLimit - needed) {
        delete candidate;
        return FilterResult::Limit;
    }
    candidate->storage = needed;
    for (uint32_t i = 0; i < d.count; ++i)
        if (candidate->ops[i].op == FilterOp::GaussianBlur) {
            for (uint32_t axis = 0; axis < 2; ++axis) {
                const float sigma = axis ? candidate->ops[i].y : candidate->ops[i].x;
                if (sigma < 0.0001f)
                    continue;
                if (axis && sigma == candidate->ops[i].x) {
                    candidate->kernels[i * 2 + axis] = candidate->kernels[i * 2];
                    continue;
                }
                const int radius = int(ceilf(sigma * 3));
                const uint32_t taps = 2 * radius + 1;
                auto* weights = tvg::malloc<float>(size_t(taps) * sizeof(float));
                if (!weights) {
                    delete candidate;
                    return FilterResult::FailedAllocation;
                }
                candidate->kernels[i * 2 + axis] = weights;
                float total = 0;
                for (int k = -radius; k <= radius; ++k) {
                    float w = expf(-float(k * k) / (2 * sigma * sigma));
                    weights[k + radius] = w;
                    total += w;
                }
                for (uint32_t k = 0; k < taps; ++k)
                    weights[k] /= total;
            }
        }
    auto* previous = impl;
    impl = candidate;
    delete previous;
    return FilterResult::Success;
}

FilterResult FilterGraph::apply(const FilterSource& sourceDescriptor, const FilterTarget& targetDescriptor,
                                const FilterOptions& optionDescriptor, FilterStats* statistics) const noexcept
{
#ifndef THORVG_CPU_ENGINE_SUPPORT
    (void)sourceDescriptor;
    (void)targetDescriptor;
    (void)optionDescriptor;
    (void)statistics;
    return FilterResult::NonSupport;
#else
    const FilterSource source = sourceDescriptor;
    const FilterTarget target = targetDescriptor;
    const FilterOptions options = optionDescriptor;
    if (!impl) return FilterResult::Unconfigured;
    if (!surfaceValid(source.data, source.width, source.height, source.stride, source.capacity)
        || !surfaceValid(target.data, target.width, target.height, target.stride, target.capacity)
        || source.width != target.width || source.height != target.height) return FilterResult::InvalidArguments;
    auto aliasesPixels = [&](const void* metadata, uint64_t bytes) {
        return overlaps(metadata, bytes, source.data, source.capacity * sizeof(uint32_t))
            || overlaps(metadata, bytes, target.data, target.capacity * sizeof(uint32_t));
    };
    if (aliasesPixels(&sourceDescriptor, sizeof(sourceDescriptor))
        || aliasesPixels(&targetDescriptor, sizeof(targetDescriptor))
        || aliasesPixels(&optionDescriptor, sizeof(optionDescriptor))
        || (statistics && aliasesPixels(statistics, sizeof(*statistics)))) return FilterResult::InvalidArguments;
    if (statistics) *statistics = {};
    Scratch scratch(options);
    auto finish = [&]() {
        if (statistics) *statistics = scratch.stats;
        return scratch.result;
    };
    uint32_t width = source.width, height = source.height;
    uint64_t count = uint64_t(width) * height;
    if (options.optimize && shadowChain(impl->ops, impl->count, impl->refs, impl->output, impl->region)) {
        Allocation pixels(scratch, count * sizeof(uint32_t));
        if (!pixels.data
            || !shadow(scratch, source, static_cast<uint32_t*>(pixels.data), impl->ops, impl->region, impl->kernels[0]))
            return finish();
        scratch.stats.alphaOperations += 2;
        scratch.stats.reusedSurfaces += 1;
        scratch.stats.fusedGraphs += 1;
        if (!scratch.spend(count)) return finish();
        for (uint32_t y = 0; y < height; ++y)
            memcpy(target.data + size_t(y) * target.stride,
                   static_cast<const uint32_t*>(pixels.data) + size_t(y) * width, size_t(width) * 4);
        return finish();
    }
    Pool pool(scratch, impl->count + 3);
    Allocation viewsMemory(scratch, uint64_t(impl->count) * sizeof(View));
    Allocation usesMemory(scratch, uint64_t(impl->count) * sizeof(uint32_t));
    if (!pool.slots || !viewsMemory.data || !usesMemory.data) return finish();
    auto* views = static_cast<View*>(viewsMemory.data);
    auto* uses = static_cast<uint32_t*>(usesMemory.data);
    for (uint32_t i = 0; i < impl->count; ++i)
        new (views + i) View();
    memcpy(uses, impl->uses, size_t(impl->count) * sizeof(uint32_t));
    auto input = [&](uint32_t id) -> View {
        if (id == Graphic || id == Alpha)
            return {source.data, width, source.stride, false, id == Alpha, -1};
        return views[id];
    };
    auto release = [&](uint32_t id) {
        if (id < impl->count && --uses[id] == 0) pool.drop(views[id].slot);
    };
    for (uint32_t i = 0; i < impl->count; ++i) {
        const auto& op = impl->ops[i];
        View a = input(Graphic), b = a;
        if (op.op == FilterOp::GaussianBlur || op.op == FilterOp::Offset || op.op == FilterOp::CompositeIn) a = input(op.input);
        if (op.op == FilterOp::CompositeIn) b = input(op.input2);
        bool alpha = options.optimize && (op.op == FilterOp::GaussianBlur || op.op == FilterOp::Offset || op.op == FilterOp::CompositeIn) && a.alphaOnly;
        if (op.op == FilterOp::Flood) alpha = options.optimize && !(op.rgba & 0xffffff);
        if (op.op == FilterOp::Merge) {
            alpha = options.optimize;
            for (uint32_t j = 0; j < op.mergeCount; ++j)
                if (!input(impl->refs[op.mergeFirst + j]).alphaOnly) alpha = false;
        }
        int32_t slot = pool.take(count * (alpha ? 1 : 4));
        if (slot < 0) return finish();
        View out{pool.slots[slot].data, width, width, alpha, alpha, slot};
        views[i] = out;
        if (alpha) ++scratch.stats.alphaOperations;
        if (!scratch.spend(count)) return finish();
        switch (op.op) {
            case FilterOp::GaussianBlur: {
                int32_t tmpSlot = pool.take(count * (alpha ? 1 : 4));
                if (tmpSlot < 0) return finish();
                View tmp{pool.slots[tmpSlot].data, width, width, alpha, alpha, tmpSlot};
                bool ok = blur(scratch, tmp, a, op.x, true, height, impl->kernels[i * 2])
                    && blur(scratch, out, tmp, op.y, false, height, impl->kernels[i * 2 + 1]);
                pool.drop(tmpSlot);
                if (!ok) return finish();
                break;
            }
            case FilterOp::Offset:
                if (!scratch.spend(count * (alpha ? 4 : 16))) return finish();
                for (uint32_t y = 0; y < height; ++y)
                    for (uint32_t x = 0; x < width; ++x) {
                        float fx = float(x) - op.x, fy = float(y) - op.y;
                        int ix = int(floorf(fx)), iy = int(floorf(fy));
                        fx -= ix;
                        fy -= iy;
                        uint32_t pixel = 0;
                        for (uint32_t c = alpha ? 3 : 0; c < 4; ++c) {
                            float sum = 0;
                            for (int yy = 0; yy < 2; ++yy)
                                for (int xx = 0; xx < 2; ++xx)
                                    if (ix + xx >= 0 && iy + yy >= 0 && ix + xx < int(width) && iy + yy < int(height))
                                        sum += channel(a.pixel(size_t(iy + yy) * width + ix + xx), c)
                                            * (xx ? fx : 1 - fx) * (yy ? fy : 1 - fy);
                            pixel |= filtermath::roundPositive(sum) << (c * 8);
                        }
                        put(out, size_t(y) * width + x, pixel);
                    }
                break;
            case FilterOp::Flood: {
                uint32_t pixel = premultiply(op.rgba);
                for (size_t j = 0; j < count; ++j)
                    put(out, j, pixel);
                break;
            }
            case FilterOp::CompositeIn:
                for (size_t j = 0; j < count; ++j)
                    put(out, j, attenuate(a.pixel(j), b.pixel(j) >> 24));
                break;
            case FilterOp::Merge:
                if (!scratch.spend(count * op.mergeCount * (alpha ? 1 : 4))) return finish();
                memset(const_cast<void*>(out.data), 0, size_t(count) * (alpha ? 1 : 4));
                for (uint32_t j = 0; j < op.mergeCount; ++j) {
                    View layer = input(impl->refs[op.mergeFirst + j]);
                    for (size_t k = 0; k < count; ++k)
                        put(out, k, over(layer.pixel(k), out.pixel(k)));
                }
                break;
        }
        if (!crop(scratch, out, op.region, height)) return finish();
        if (op.op == FilterOp::GaussianBlur || op.op == FilterOp::Offset || op.op == FilterOp::CompositeIn) release(op.input);
        if (op.op == FilterOp::CompositeIn) release(op.input2);
        if (op.op == FilterOp::Merge)
            for (uint32_t j = 0; j < op.mergeCount; ++j)
                release(impl->refs[op.mergeFirst + j]);
        if (uses[i] == 0) pool.drop(slot);
    }
    View final = views[impl->output];
    if (final.bytePlane) {
        int32_t slot = pool.take(count * 4);
        if (slot < 0) return finish();
        View expanded{pool.slots[slot].data, width, width, false, false, slot};
        if (!scratch.spend(count)) return finish();
        for (size_t i = 0; i < count; ++i)
            put(expanded, i, final.pixel(i));
        final = expanded;
    }
    if (!crop(scratch, final, impl->region, height) || !scratch.spend(count)) return finish();
    // Every possible reported failure precedes publication, including in-place use.
    const auto* pixels = static_cast<const uint32_t*>(final.data);
    for (uint32_t y = 0; y < height; ++y)
        memcpy(target.data + size_t(y) * target.stride, pixels + size_t(y) * width, size_t(width) * 4);
    return finish();
#endif
}
}  // namespace tvg
