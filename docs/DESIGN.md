# gridclaw design

This file is the durable record of why `cudaclaw` is being replaced and how.

## 1. The rename

- Old name: **cudaclaw** (CUDA + claw). It names the binding, not the thing, and that binding
  cannot build today.
- New name: **gridclaw**. *Grid* is the cell grid the engine dispatches commands over; *claw* is
  the persistent worker, carried over from cudaclaw.
- Name is free on crates.io and on GitHub (`SuperInstance/gridclaw`) as of 2026-12-29.

## 2. Verified defects in cudaclaw today

Each line below was checked by reading the source on 2026-12-28/29.

| # | defect | where |
|---|---|---|
| 1 | No library target at all; the crate is a binary. `tests/installer.rs` does `use cudaclaw::installer;` and cannot compile, so the rewrite starts with no test net. | `ls src/lib.rs` -> missing; `tests/installer.rs:2` |
| 2 | The `cuda` feature cannot build: `include_bytes!("../../kernels/executor.ptx")` (and 3 more variants) point at files that do not exist. | `src/cuda_claw.rs:167-170`; `ls kernels/*.ptx` -> none |
| 3 | `crate::installer::nvrtc_muscle_compiler` is called but never declared. | `src/cuda_claw.rs:172-196`; `src/installer/mod.rs` declares only `llm`, `simulation`, `hardware_probe`, `role_profile` |
| 4 | `#[cfg(feature = "nvrtc")]` is used, but no `nvrtc` feature exists. | `src/ramify/nvrtc_compiler.rs:127,420,494,585,609`; `Cargo.toml:34-37` has only `default`, `cuda`, `gpu-metrics` |
| 5 | `cust 0.3.2` is the only GPU binding: 68 `cust::` lines across 10 files. | `grep -rn 'cust::' src` |
| 6 | `build.rs` compiles kernels with nvcc at build time and hardcodes a Windows VS2019 MSVC `--compiler-bindir`. | `build.rs:16,44-55,66-75` |
| 7 | `reqwest 0.11` pulls `native-tls` -> `openssl-sys`, a non-CUDA native dep to drop for a pure-Rust build. | `Cargo.lock:722,731,831` |

### ABI mismatch between the Rust host and the CUDA kernel

`kernels/shared_types.h` says its `Command` struct "MUST match Rust Command struct exactly".
It does not, and the enums disagree too:

| field | Rust `cuda_claw.rs:47-56` | CUDA `kernels/shared_types.h:53-65` |
|---|---|---|
| `cmd_type` values | `Add=1, Subtract=2, Multiply=3, Divide=4, ... SpreadsheetEdit=9` | `EDIT_CELL=1, SYNC_CRDT=2, SHUTDOWN=3` |
| `data_a`, `data_b`, `result` | `f64` (8 bytes each) | `float` (4 bytes each) |
| tail fields | `batch_data: u64` only | `batch_data: u64`, `batch_count`, `_padding`, `result_code` |
| total size | 48 bytes | 48 bytes |

Both happen to total 48 bytes, which is why the size assertions pass; the fields do not line up
from offset 16 on, and a `CommandType::Add` (1) reaches the kernel as `EDIT_CELL` (1). Any
CUDA backend must reconcile this with a single canonical enum and layout before it can be
trusted. gridclaw's `command` module keeps the host numbering for now and documents the conflict.

## 3. Target architecture — three tiers

| tier | what | crate | status |
|---|---|---|---|
| 0 | CPU reference: std threads, SPSC ring, cell map | none (std only) | **this crate, Phase 0** |
| 1 | portable GPU: kernels written once, run on CUDA/Vulkan/Metal | `cubecl` 0.12 / `cubecl-cuda` (candidate) | Phase 2 |
| 2 | CUDA extras behind a feature | `cudarc` 0.19 in place of `cust` 0.3.2 | Phase 3 |
| fallback | wide GPU support, WGSL rewrite | `wgpu` 31 + `naga` 31 | only if needed |

The CPU tier is the reference implementation: every GPU backend must reproduce its results.

## 4. Phases

- **Phase 0 — the core (this repo).** `Command`/`CommandType`, bounded lock-free SPSC ring
  (`Producer`/`Consumer`), CPU `Machine` + `Engine`, tests. No CUDA, no deps, no build script.
- **Phase 1 — port the host logic.** Move the non-CUDA pieces of cudaclaw (dispatcher, runtime,
  CRDT cell merge, spreadsheet bridge) behind a `Backend` trait; make the existing unit tests
  compile against the library; keep gridclaw dependency-light.
- **Phase 2 — portable GPU backend.** Rewrite kernels in cubecl; drop the single-block
  persistent-kernel assumption (the engine is a command queue plus batches, not a spin loop).
- **Phase 3 — optional CUDA extras.** cudarc behind a `cuda` feature; NVML metrics behind
  `gpu-metrics`; both optional, neither required to build.
- **Phase 4 — retire cudaclaw.** Publish gridclaw, point the cudaclaw repo at it, archive.

## 5. What replacement loses (function-loss table)

| capability | pure-Rust alternative | what is lost |
|---|---|---|
| persistent CUDA kernel (1 block, spin on queue) | CPU engine thread polling the SPSC ring; GPU batches later | sub-microsecond GPU poll latency; the spin loop is replaced by sleep/yield polling |
| unified memory zero-copy | host memory + explicit staging copy | zero-copy host/device sharing; needs a copy step |
| warp intrinsics (`__shfl`, `__ballot`) | rayon data parallelism | warp masks and lane-specific tricks; express as data-parallel ops instead |
| NVRTC JIT, PTX templates | precompiled kernels per backend | runtime code specialization by unroll factor/template |
| NVML metrics | optional `gpu-metrics` feature | nothing if the feature is off |

## 6. Non-negotiables carried over

- License MIT (from cudaclaw).
- The 48-byte `Command` layout (size, alignment and field offsets) and the 1024-slot
  `QUEUE_SIZE` stay documented constants; any change to them is a breaking change. They are
  pinned by a const assert in `src/command.rs` and `tests/ported_cudaclaw.rs::test_memory_alignment`.
- The 49,192-byte figure is **cudaclaw's C-ABI `CommandQueueHost` framing** (1024 × 48-byte
  commands + 40 metadata bytes), mirrored only by a test-local `#[repr(C, packed(8))]` struct in
  `tests/ported_cudaclaw.rs::test_memory_alignment`. It is compatibility framing, not gridclaw's
  live queue struct: gridclaw's ring is an internal `Arc<Inner>` allocation whose layout is an
  implementation detail, not a documented constant.
- Do not silently turn unknown command ids into `NoOp`: `CommandType::from_u32` returns `Option`.
