# Bounded CPU filter graphs

This experimental extension adds `tvg::FilterGraph` to the 1.1.2 baseline.
It accepts typed C++ descriptors directly and requires no SVG/XML parser.
It supports sRGB Gaussian blur, fractional offset, flood, composite-in and
ordered merge with `SourceGraphic` and `SourceAlpha` inputs. SVG-loader graph
construction, other operations and GPU execution are later work.

CPU coverage, convolution and fractional-offset rounding uses a private bounded
nonnegative conversion instead of a general `lroundf` call. Promoting the float
to double before adding 0.5 preserves ties and their immediate predecessors;
float addition alone can round a predecessor up to the wrong integer. Callers
prove finite values in [0, 2^24]. Convolution order, per-stage byte rounding,
region coverage and fractional interpolation remain unchanged. Tests compare
the helper with `lroundf` at 65,536 half-integer boundaries and adjacent floats,
and at 200,000 additional bounded float bit patterns.

`configure()` copies descriptors and validates the owned snapshot. Inputs refer
only to preceding operation IDs or the two source constants. A failed configure
preserves the prior graph. The bounds are 256 operations, 1,024 merge references,
2,048 pixels per surface axis, sigma up to 128 and displacement up to 32,768.
Regions use finite, ordered device-pixel edges; empty regions are supported.

Gaussian weights are owned by the configured graph and reused by `apply()`.
`configure(desc, storageLimit)` bounds the combined payload of the existing and
candidate configurations; its default is 32 MiB. `storageBytes()` reports the
current configuration payload, including descriptors, references and kernels,
but excluding allocator overhead and the graph handle. Allocation or budget
failure preserves the previous graph. Kernel sizes are derived from the validated
owned descriptor copy. The storage limit is independent of per-call scratch.

`apply()` is synchronous. Source and target surfaces contain premultiplied
`uint32_t` pixel words `0xAABBGGRR`, independent of host byte order. Stride and
capacity are measured in pixels. Metadata/options/statistics and private graph
storage must be disjoint from pixels. Source pixels remain immutable through
completion. Source and target pixels may overlap: publication happens after the
last input use. Every reported failure leaves target pixels and padding intact.
Statistics are written only after validating an executable call.

```cpp
// Source/target point to already-owned, aligned pixel storage.
auto* graph = tvg::FilterGraph::gen();
if (!graph) return;
tvg::FilterPrimitive blur;
blur.op = tvg::FilterOp::GaussianBlur;
blur.input = tvg::FilterGraph::SourceAlpha;
blur.x = blur.y = 1.25f;
blur.region = {0, 0, float(width), float(height)};
tvg::FilterGraphDesc description {&blur, 1, nullptr, 0, 0, blur.region};
if (graph->configure(description) == tvg::FilterResult::Success) {
    tvg::FilterSource input {source, width, height, stride, capacity};
    tvg::FilterTarget output {target, width, height, stride, capacity};
    auto result = graph->apply(input, output);
    // Handle InvalidArguments, NonSupport, Limit or FailedAllocation explicitly.
    (void)result;
}
delete graph;
```

The caller supplies a normal thread with an initialized allocator. Graph-only
execution does not create workers or depend on the canvas engine lifetime.
Exclude configure/destruction from apply calls; independent const calls can use
separate inputs, outputs and statistics. The no-fenv profile uses normal nearest
floating-point arithmetic. Heap allocation overhead and configured graph storage
are separate from the per-call scratch payload limit.

The generic evaluator preserves transparent samples, per-primitive/final region
coverage, separable convolution rounding and bilinear offset order. Optimized
execution propagates alpha-only planes, reuses surfaces after their final
consumer, and recognizes a fully checked common shadow chain. Its fused kernel
retains each intermediate rounding and coverage step. A nonmatching graph uses
the generic supported operations. `FilterOptions::optimize = false` selects the
RGBA evaluator for differential tests. No stock `DropShadow` substitution occurs.

The fused shadow evaluator scans the nonzero source rectangle and limits
separable convolution to its conservatively expanded support. It skips only taps
known to be zero, retaining scalar accumulation order and byte rounding. The
unshifted SourceGraphic contribution is retained even for offscreen shadows or
noncanonical RGB in a transparent source pixel. Both fractional-offset sample
rows are tested. Empty sources and clipped edges preserve the generic result.
Coverage uses at most three rows: first, last and one full interior row. Fractional
corners retain the original float product and single rounding. Attenuation by 255
is skipped as an exact identity. Conservative full-surface work charging is
retained; this optimization does not raise the accepted-work bound.

The default per-call bounds are 64 MiB scratch payload and one billion abstract
pixel/sample work units. `FilterStats` reports the measured scratch high-water
mark, charged work, alpha operations, reused surfaces and fused graphs. Failure
at either budget returns `FilterResult::Limit`; it never publishes partial
pixels. These are CPU allocation/work bounds, not a hard process-memory or
wall-clock guarantee.

`test/testFilterGraph.cpp` covers generic/optimized equality, near-miss graph
guards, fractional regions/offsets, anisotropic blur, padded surfaces, in-place
publication, immutable configuration, malformed descriptors and budget errors.
No browser-conformance or non-host hardware result is implied by these tests.
Sparse/empty alpha, corner pixels, negative and large fractional displacements,
cached-kernel lifetime and failed reconfiguration are also compared with the
generic evaluator under ASan, UBSan and LeakSanitizer in the EBS host suite.
