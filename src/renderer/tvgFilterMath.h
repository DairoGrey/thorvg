/* Copyright (c) 2026 ThorVG project. SPDX-License-Identifier: MIT */
#pragma once
#include <cstdint>

namespace tvg {
namespace filtermath {

// Filter coverage, interpolation and convolution operate on finite nonnegative
// channel values. The conservative upper bound (2^24) fits uint32_t. Conversion
// through double retains every float's half-integer boundary before truncation;
// adding 0.5f in float would incorrectly round values just below some ties.
inline uint32_t roundPositive(float value) noexcept
{
    return uint32_t(double(value) + 0.5);
}

}
}
