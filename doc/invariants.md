# Invariants of the CPU scorer and CLI

Run `zig build test --release=fast` for native C and CLI tests (Python 3).
Run `python3 tests/prove.py` with `z3-solver` installed for the arithmetic
checks. The latter checks satisfiability of the premises and then looks for a
counterexample to each claim. It reads constants and Zig shuffle masks from
the sources. The other expressions are hand translations. Review them when
changing the loops. No solver dependency is needed to build the library.

## Counterexamples and resulting contracts

| Assumption | Witness | Resolution |
| --- | --- | --- |
| Positive dimensions make every intermediate fit in int | Height 67,108,863 gives 33,554,432 reduced rows. The last of 64 strips multiplies by 64 before dividing, reaching 2^31. | Widen the boundary product and enforce dimension and area limits before allocation. |
| Any nonzero stride works | Two float RGB pixels need 24 bytes. Strides 20 and 25 overlap a row or misalign the next one. A negative stride converts to size_t. | Validate the data alignment, stride, and representable span before advancing either ring. |
| All thread requests convert to int | 2^31 converts to INT_MIN on the tested target. Subtracting one then overflows. | Cap before converting. Allocate the pool at its required 64-byte alignment. |
| Every context can read the lazy 16-bit table pointer | First 16-bit use writes the pointer while an unrelated 8-bit call copies it without joining pthread_once. | Use a fixed array. Only 16-bit calls read elements, after pthread_once returns. |
| A successful context has complete filters | Failure of the inverse transform's temporary allocation used to silently leave zero coefficients. | Reuse the writable frequency scratch. Reserve all pyramid storage before processing. |
| All model values are usable | Unknown enum values and missing custom data selected FHD. Zero contrast divides by zero. | Reject invalid presets and custom parameters. The CLI rejects misspelled names. |
| JOD lies in [0,10] | On ARM64, 127×127 solid green versus magenta at FHD gives about −5.48. For Q above (10/A)^(1/e), 10 − A Q^e is negative. | Document the unclamped range. A score of 10 also does not imply byte equality, for example when ignoring alpha. |
| A valid image retains dimensions after deinit | The grayscale-alpha PAM branch read an image after deinit assigned undefined to it. | Construct the return value before deferred cleanup. |
| Equal Y4M sizes imply comparable timelines | 30/1 and 60/1 with the same frame count cover different durations. | Compare rates by cross multiplication in u64. Two u32 factors have product below 2^64. |
| Any path interpolates into JSON | A double quote terminates the string. The banner also preceded the document. | Encode paths with the JSON formatter and suppress the banner in JSON mode. |

## Proof obligations and induction arguments

* **Rows and strips.** Let H = ceil(h/2) and f(i) = floor(iH/n).
  The solver checks monotonicity and endpoints. Half-open strips share
  boundaries, so their union is [0,H) and disjoint. Doubling and clipping
  gives [0,h). A strip [a,b) reads raw rows 2a−2 through 2b inclusive,
  first five then two at a time. Only raw rows inside its doubled interval
  are stored. Those rows reflect to themselves. Overlapping halo reads
  therefore do not produce duplicate writes. Five consecutive rows have
  distinct slots modulo five. Advancing by two replaces the oldest two.
* **Spatial storage.** Each reduced axis is positive and nonincreasing.
  Level one and level two therefore bound later odd and even levels.
  A single-level pyramid instead reserves a full plane in A. If more than
  256 taps are needed, B slots 0 and 4 hold full planes during level zero,
  before level two writes B. Each border uses two rows of sw+2 and two
  columns of sh. The largest tile has at most min(width,960)+16 columns
  including halo. Its stride accommodates even the last paired expansion
  store on an odd width. Per worker, 4(6+1+24+16)+7+16 = 211 strides
  suffice. The separate ingest layout needs 6w+30ceil(w/2) floats and
  dominates the temporal and reduction layouts. Dispatches reuse their
  maximum, never their sum.
* **Streaming blur.** At row y the consumer needs rows y−8 through y+8
  or through y+11 for four outputs, clipped to the image. The producer
  starts at the first needed row, emits consecutive pairs and stops at
  the first pair covering the requested end. Requested ends never decrease
  as y advances by the batch size. At most one extra row is produced.
  Thus at most 21 blur rows and 13 difference rows must coexist. Distinct
  live indices cannot alias modulo 24 and 16 respectively.
* **Temporal order.** Reset sets count and head to zero, so no old slot is
  observable. Inserting decrements the head modulo capacity. Each retained
  age k now appears at age k+1 in the same slot, as checked by the solver.
  Clamping age to count−1 repeats the oldest available frame. Combining
  its weights is distributivity over the reals. The first frame uses unit
  sustained weights and excludes the transient channel. After reset this
  is again the first-frame path.
* **Workers.** One caller owns a context. Each atomic fetch-add returns
  a distinct chunk start in modification order. Contiguous chunks clipped
  at the end partition the job. Publication precedes the generation
  increment, observed by acquire loads. Every participant decrements the
  same completion counter after writing its own partials. The acquire/release
  RMW chain publishes all partials before reuse. In the sequentially
  consistent sleep handshake, a missed publication requires the waiter's
  check to precede publication. Its registration then precedes the
  publisher's inspection. The mutex closes the gap between this check and
  waiting. The same reasoning applies to the final decrement and the main
  waiter. The solver checks only the event-order implication. Progress
  assumes scheduling and successful pthread operations.
* **SIMD and lookup tables.** The solver checks the two reduction load
  bounds, halo taps, interpolation neighbors and centered chroma loads.
  Co-sited chroma starts at 1 and its lowest offset is −1. Four clamped
  neighboring chroma rows differ by at most three, so distinct rows occupy
  distinct cache slots. The two Zig interleavers are checked by evaluating
  every shuffle on distinct lane labels. For nonnegative p and positive m,
  the real-valued masked ratio p/(m+p) is in [0,1). This is a local bound,
  not a bound of zero on the final JOD.

## Limits of the evidence

The API has no buffer length. The caller must supply the span in cvvdp.h,
keep it stable during the call, and supply finite float pixels. Integer input
is decoded as sRGB and float input as linear, regardless of the transfer tag.
The custom display limits reserve headroom for half storage and the frame
rate limit bounds the quadratic filter construction to 4,097 taps. These
are implementation limits, not physical bounds.

The proofs do not certify the compiler, allocator, external decoders, all
thread interleavings, or perceptual equivalence. FP16 rounding, approximate
powers and scheduling-dependent summation preclude assuming bitwise parity.
The tests check representative scores, reset, thread-count agreement, scalar
versus native reduction, and both temporal paths. Cross-compilation alone
does not exercise AVX2.
