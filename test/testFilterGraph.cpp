/* Copyright (c) 2026 ThorVG project. SPDX-License-Identifier: MIT */
#include <thorvg.h>
#include "config.h"
#include "catch.hpp"
#include <vector>
#include <memory>
#include <cmath>
#include <limits>
#include <cstring>
#include "../src/renderer/tvgFilterMath.h"

using namespace tvg;

TEST_CASE("Filter channel rounding preserves float tie boundaries", "[tvgFilterGraph]")
{
    for (uint32_t n = 0; n < 65536; ++n) {
        float tie = float(n) + 0.5f;
        for (float value : {std::nextafter(tie, 0.0f), tie,
                            std::nextafter(tie, std::numeric_limits<float>::infinity())})
            REQUIRE(filtermath::roundPositive(value) == uint32_t(std::lround(value)));
    }
    uint32_t seed = 0x735ca9;
    for (uint32_t i = 0; i < 200000; ++i) {
        seed = seed * 1664525u + 1013904223u;
        uint32_t bits = seed % 0x4b800001u; // all finite float encodings from +0 through 2^24
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        REQUIRE(filtermath::roundPositive(value) == uint32_t(std::lround(value)));
    }
    REQUIRE(filtermath::roundPositive(-0.0f) == 0);
}

namespace
{
FilterGraphDesc shadow(std::vector<FilterPrimitive>& p, std::vector<uint32_t>& refs, FilterRegion region)
{
    p.assign(5, FilterPrimitive{});
    for (auto& op : p)
        op.region = region;
    p[0].op = FilterOp::GaussianBlur;
    p[0].input = FilterGraph::SourceAlpha;
    p[0].x = p[0].y = 0.9f;
    p[1].op = FilterOp::Offset;
    p[1].input = 0;
    p[1].y = 1.6f;
    p[2].op = FilterOp::Flood;
    p[2].rgba = 0x80302010;
    p[3].op = FilterOp::CompositeIn;
    p[3].input = 2;
    p[3].input2 = 1;
    p[4].op = FilterOp::Merge;
    p[4].mergeCount = 2;
    refs = {3, FilterGraph::SourceGraphic};
    return {p.data(), uint32_t(p.size()), refs.data(), uint32_t(refs.size()), 4, region};
}
std::vector<uint32_t> source(uint32_t w, uint32_t h, uint32_t stride)
{
    std::vector<uint32_t> pixels(size_t(stride) * h, 0x12345678);
    uint32_t seed = 19327;
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            seed = seed * 1664525u + 1013904223u;
            uint32_t a = seed >> 24;
            pixels[size_t(y) * stride + x] = ((seed & 255) * a / 255)
                | ((((seed >> 8) & 255) * a / 255) << 8)
                | ((((seed >> 16) & 255) * a / 255) << 16) | (a << 24);
        }
    return pixels;
}
void differential(const FilterGraphDesc& descriptor, uint32_t w, uint32_t h, bool fused)
{
    auto graph = std::unique_ptr<FilterGraph>(FilterGraph::gen());
    REQUIRE(graph);
    REQUIRE(graph->configure(descriptor) == FilterResult::Success);
    auto input = source(w, h, w + 3);
    std::vector<uint32_t> generic(size_t(w + 5) * h, 0x13572468), optimized = generic;
    FilterSource src{input.data(), w, h, w + 3, input.size()};
    FilterOptions options;
    options.optimize = false;
    FilterTarget dst{generic.data(), w, h, w + 5, generic.size()};
    REQUIRE(graph->apply(src, dst, options) == FilterResult::Success);
    options.optimize = true;
    dst.data = optimized.data();
    FilterStats stats;
    REQUIRE(graph->apply(src, dst, options, &stats) == FilterResult::Success);
    REQUIRE(generic == optimized);
    REQUIRE(stats.fusedGraphs == unsigned(fused));
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = w; x < w + 5; ++x)
            REQUIRE(optimized[size_t(y) * (w + 5) + x] == 0x13572468);
    auto inplace = input;
    FilterSource same{inplace.data(), w, h, w + 3, inplace.size()};
    FilterTarget sameTarget{inplace.data(), w, h, w + 3, inplace.size()};
    REQUIRE(graph->apply(same, sameTarget, options) == FilterResult::Success);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
            REQUIRE(inplace[size_t(y) * (w + 3) + x] == generic[size_t(y) * (w + 5) + x]);
}
}  // namespace

TEST_CASE("Filter graph exact scalar optimization", "[tvgFilterGraph]")
{
#ifdef THORVG_CPU_ENGINE_SUPPORT
    std::vector<FilterPrimitive> primitives;
    std::vector<uint32_t> refs;
    auto d = shadow(primitives, refs, {0.25f, 0.125f, 30.75f, 18.625f});
    differential(d, 32, 20, true);
    for (int variant = 0; variant < 8; ++variant) {
        d = shadow(primitives, refs, {0.25f, 0.125f, 30.75f, 18.625f});
        if (variant == 0) primitives[1].x = 0.3f;
        if (variant == 1) primitives[0].y = 1.2f;
        if (variant == 2) primitives[0].region.right -= 0.125f;
        if (variant == 3) d.region.bottom -= 0.125f;
        if (variant == 4) primitives[0].input = FilterGraph::SourceGraphic;
        if (variant == 5) primitives[3].input2 = 0;
        if (variant == 6) {
            refs[0] = FilterGraph::SourceGraphic;
            refs[1] = 3;
        }
        if (variant == 7) primitives[0].x = primitives[0].y = 0;
        differential(d, 32, 20, false);
    }
    d = shadow(primitives, refs, {-1.25f, -0.5f, 12.5f, 7.25f});
    primitives[1].y = -1.6f;
    differential(d, 13, 9, true);
    d.region = {0, 0, 0, 0};
    differential(d, 13, 9, false);
#endif
}

TEST_CASE("Filter graph configuration and failure publication", "[tvgFilterGraph]")
{
#ifdef THORVG_CPU_ENGINE_SUPPORT
    auto graph = std::unique_ptr<FilterGraph>(FilterGraph::gen());
    REQUIRE(graph);
    auto pixels = source(7, 5, 9);
    std::vector<uint32_t> destination(11 * 5, 0x13572468);
    FilterSource input{pixels.data(), 7, 5, 9, pixels.size()};
    FilterTarget output{destination.data(), 7, 5, 11, destination.size()};
    REQUIRE(graph->apply(input, output) == FilterResult::Unconfigured);
    REQUIRE(graph->configure({}) == FilterResult::InvalidArguments);
    std::vector<FilterPrimitive> primitives(1);
    primitives[0].op = FilterOp::Flood;
    primitives[0].rgba = 0x80204060;
    primitives[0].region = {0, 0, 7, 5};
    // Unused input IDs are ignored, never used as unchecked array indices.
    primitives[0].input = primitives[0].input2 = 123456;
    FilterGraphDesc d{primitives.data(), 1, nullptr, 0, 0, primitives[0].region};
    REQUIRE(graph->configure(d) == FilterResult::Success);
    primitives[0].rgba = 0;  // Graph owns its descriptor snapshot.
    FilterOptions options;
    options.scratchLimit = 0;
    REQUIRE(graph->apply(input, output, options) == FilterResult::Limit);
    REQUIRE(destination == std::vector<uint32_t>(55, 0x13572468));
    options.scratchLimit = 64 * 1024 * 1024;
    options.workLimit = 0;
    REQUIRE(graph->apply(input, output, options) == FilterResult::Limit);
    REQUIRE(destination == std::vector<uint32_t>(55, 0x13572468));
    options.workLimit = 1000000000;
    auto* aliasedStats = reinterpret_cast<FilterStats*>(destination.data());
    REQUIRE(graph->apply(input, output, options, aliasedStats) == FilterResult::InvalidArguments);
    REQUIRE(destination == std::vector<uint32_t>(55, 0x13572468));
    auto invalid = output;
    invalid.capacity = 1;
    REQUIRE(graph->apply(input, invalid, options) == FilterResult::InvalidArguments);
    REQUIRE(destination == std::vector<uint32_t>(55, 0x13572468));
    REQUIRE(graph->apply(input, output, options) == FilterResult::Success);
    for (unsigned y = 0; y < 5; ++y)
        for (unsigned x = 0; x < 11; ++x)
            REQUIRE(destination[y * 11 + x] == (x < 7 ? 0x80102030u : 0x13572468u));
    auto saved = destination;
    primitives[0].op = FilterOp::Offset;
    primitives[0].input = 0;
    REQUIRE(graph->configure(d) == FilterResult::InvalidArguments);
    REQUIRE(graph->apply(input, output, options) == FilterResult::Success);
    REQUIRE(destination == saved);
    primitives[0].input = FilterGraph::SourceGraphic;
    primitives[0].x = std::numeric_limits<float>::quiet_NaN();
    REQUIRE(graph->configure(d) == FilterResult::InvalidArguments);
    primitives[0].x = 0;
    primitives[0].op = static_cast<FilterOp>(255);
    REQUIRE(graph->configure(d) == FilterResult::NonSupport);
#endif
}

TEST_CASE("Filter graph last-consumer reuse preserves branches and early output", "[tvgFilterGraph]")
{
#ifdef THORVG_CPU_ENGINE_SUPPORT
    auto graph = std::unique_ptr<FilterGraph>(FilterGraph::gen());
    REQUIRE(graph);
    std::vector<FilterPrimitive> ops(8);
    for (auto& op : ops)
        op.region = {0, 0, 9, 5};
    ops[0].rgba = 0x800000ff;
    ops[1].op = FilterOp::Offset;
    ops[1].input = 0;
    ops[2].op = FilterOp::CompositeIn;
    ops[2].input = 0;
    ops[2].input2 = 1;
    ops[3].op = FilterOp::Offset;
    ops[3].input = FilterGraph::SourceAlpha;
    ops[4].op = FilterOp::CompositeIn;
    ops[4].input = 2;
    ops[4].input2 = 3;
    ops[5].op = FilterOp::Merge;
    ops[5].mergeCount = 4;
    std::vector<uint32_t> refs{2, 4, 2, FilterGraph::SourceGraphic};
    // Later dead operations must not overwrite the retained earlier output.
    ops[6].rgba = 0xffffffff;
    ops[7].op = FilterOp::Offset;
    ops[7].input = 6;
    FilterGraphDesc d{ops.data(), uint32_t(ops.size()), refs.data(), uint32_t(refs.size()), 5, ops[0].region};
    REQUIRE(graph->configure(d) == FilterResult::Success);
    std::vector<uint32_t> pixels(45, 0x40201008), destination(45);
    FilterSource input{pixels.data(), 9, 5, 9, pixels.size()};
    FilterTarget output{destination.data(), 9, 5, 9, destination.size()};
    FilterOptions options;
    for (bool optimize : {false, true}) {
        options.optimize = optimize;
        FilterStats stats;
        REQUIRE(graph->apply(input, output, options, &stats) == FilterResult::Success);
        REQUIRE(stats.reusedSurfaces > 0);
        REQUIRE(stats.fusedGraphs == 0);
        // Separate rounded in-composites yield alpha/red 64 then 16.
        // Ordered merge (64, 16, 64, source) gives this premultiplied word.
        REQUIRE(destination == std::vector<uint32_t>(45, 0x9b201063));
    }
#endif
}

TEST_CASE("Sparse shadow bounds and cached kernels preserve exact output", "[tvgFilterGraph]") {
#ifdef THORVG_CPU_ENGINE_SUPPORT
    std::vector<FilterPrimitive> ops;
    std::vector<uint32_t> refs;
    auto description = shadow(ops, refs, { 0.25f, 0.5f, 18.75f, 12.25f });
    auto graph = std::unique_ptr<FilterGraph>(FilterGraph::gen());
    REQUIRE(graph);
    for (float offset : { -16.25f, -0.5f, 0.0f, 0.75f, 18.5f }) {
        ops[1].y = offset;
        REQUIRE(graph->configure(description) == FilterResult::Success);
        const auto retained = graph->storageBytes();
        REQUIRE(retained > 0);
        REQUIRE(graph->configure(description, retained) == FilterResult::Limit);
        REQUIRE(graph->storageBytes() == retained);
        for (unsigned position : { 0u, 18u, 123u, 246u, 247u }) {
            std::vector<uint32_t> input(247, 0), expected(247), actual(247);
            if (position < 247)
                input[position] = 0x80402010;
            FilterSource source { input.data(), 19, 13, 19, input.size() };
            FilterOptions generic;
            generic.optimize = false;
            REQUIRE(graph->apply(source, { expected.data(), 19, 13, 19, expected.size() }, generic)
                == FilterResult::Success);
            REQUIRE(graph->apply(source, { actual.data(), 19, 13, 19, actual.size() }) == FilterResult::Success);
            REQUIRE(actual == expected);
            REQUIRE(graph->storageBytes() == retained);
        }
    }
#endif
}
