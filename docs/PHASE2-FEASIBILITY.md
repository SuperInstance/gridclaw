# Phase 2 feasibility — probe result (2026-12-29)

Status: **probe complete, no GPU dependency added**. This records what was actually tried on the
fleet's hardware so the Phase 2 design in [PHASE2.md](PHASE2.md) stops resting on unverified
crate assumptions. Evidence legend: **[V]** verified on this box by running a command or reading a
file; **[D]** from vendor/upstream docs; **[U]** still unverified.

**Box:** NVIDIA Jetson Thor, compute capability 11.0 (sm_110a), driver 595.113, nvcc 13.5.79
(CUDA 13.2 also installed), rustc/cargo 1.100.1.

## 1. Result in one paragraph

The portable seam should land in pure Rust first, and the first concrete GPU backend should be
**cudarc 0.19.10 driving an nvcc-precompiled SASS cubin** — not cubecl. cubecl 0.12 is a
pre-release that does not build today; wgpu/naga is ruled out because WGSL has no `f64`.
**[V]** for the build failures and the cudarc/nvcc successes, **[S]** for the recommendation.

## 2. What was tried

| stack | outcome |
|---|---|
| `cubecl-cuda 0.12.0-pre.4` | **does not build** — two independent blockers, see §3 **[V]** |
| `cudarc 0.19.10` (raw driver + kernel launch) | **works** with two workarounds, see §4 **[V]** |
| plain CUDA C via `nvcc 13.5` (`-arch=sm_110`) | compiles and runs; f64 results correct **[V]** |
| `wgpu` / `naga` 31.0.1 | not viable: WGSL has no `f64` scalar **[D]** |

## 3. Why cubecl 0.12 does not build

Two blockers, either one fatal:

1. Its driver layer `cudarc 0.19.10` rejects CUDA toolkit 13.5 in `build.rs`
   (`Unsupported cuda toolkit version: 13.5`); its allowlist tops out at 13.4. **[V]**
2. Its LLVM-lowering crate `pliron-llvm 0.20.0` imports `llvm_sys::LLVM_Initialize*` symbols
   that LLVM 23 (`llvm-sys 231.0.6`) removed. This is an upstream bug, not a Thor quirk. **[V]**

Stable `cubecl 0.11.4` was not probed. **[U]**

## 4. What does work: cudarc + SASS

`cudarc 0.19.10` builds and launches on Thor when:

- `CUDARC_CUDA_VERSION=13040` is set at build time (pinning the toolkit version check), and
- kernels are loaded as **SASS cubin**, not PTX. **[V]**

f64 add/sub/mul/div through that path were bit-exact with the host. **[V]**

## 5. The driver/toolkit mismatch (affects every stack)

Toolkit 13.5 emits **PTX ISA 9.5**, which driver 595.113 (CUDA 13.2-era) cannot JIT:
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. SASS and fatbin cubins load fine; PTX JIT does not. This
hits cubecl, cudarc and raw nvcc equally, so it is a property of the box, not of any crate. **[V]**

Practical consequence for Phase 2: the build must produce a cubin for `sm_110a` at compile time
(`nvcc -gencode arch=compute_110a,code=sm_110a`) and ship/load it, rather than relying on
runtime PTX JIT. Rolling `/usr/local/cuda` back to 13.2 restores PTX JIT if a JIT path is ever
needed.

## 6. What this changes in PHASE2.md

- §12 step 1 (cubecl spike) is **answered negatively**; the spike now belongs to cudarc + cubin.
- The `cust` row of the function-loss table keeps its conclusion (drop `cust`) but the
  replacement becomes `cudarc` + precompiled cubin rather than cubecl.
- Non-CUDA backends stay out of scope: the wgpu tier cannot carry the `f64` payload. **[D]**
- Still open and unchanged: `BATCH_MAX`, coalescing window, double-buffering, GPU-vs-CPU
  conformance tolerance, atomics availability for a device-side CRDT merge. **[U]**

## 7. What this does not claim

No throughput or latency numbers. No claim that cubecl will work once 0.12 stabilises — only that
it does not build today. No claim that a cudarc backend is portable: it is the CUDA backend, and
the portability tier is now explicitly deferred.
