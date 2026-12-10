# rmeshvk

wgpu-based differentiable tetrahedral volume renderer for Radiance Meshes. Rust/WebGPU port of the rendering and training backend, replacing the Slang/CUDA pipeline.

## Viewer relighting

Energy-v1 assets use the exported mode-4 point-light material by default. The
viewer bakes visibility separately for each light and evaluates the canonical
energy closure inside camera-ray intervals, using interpolated geometric
normals and the current viewing direction. RGB Fresnel, multiple scattering,
diffuse energy allocation, and backscatter come from the exported model.
Color/intensity edits reuse visibility, including for multiple lights. A new
transport bake replaces the previous completed light snapshot atomically.

Visibility is interpolated from shared vertices; it remains an approximation to
per-sample shadow tracing. The opaque density shell and legacy render modes are
disabled for energy assets because they cannot reproduce this material. This
path costs more per frame than the former cell-color bake. Assets without
energy metadata retain the legacy diffuse approximation.

Avoiding shading behind opaque volume is already a purpose of the density
shell and its depth/Hi-Z culling. For the energy path, the outstanding work is
adapting this existing acceleration to the exported material; its current
disablement does not mean the renderer lacks shell-based occlusion technology.

The interval shader reuses per-light visibility loads and barycentric basis
terms across quadrature samples, and skips provably zero lighting contributions
while retaining their absorption. On adapters with `FLOAT32_FILTERABLE`, it uses
hardware bilinear filtering of the original float32 energy table; other adapters
retain the explicit bilinear lookup. These optimizations preserve the material
equations and absorption-coordinate sample count.

## Prerequisites

- Rust stable (`rustup` — see `rust-toolchain.toml`)
- Python 3.8+ with a virtualenv
- GPU with Vulkan or Metal support
- `maturin` (installed in the venv)

## Build

```bash
# Build entire Rust workspace
cargo build

# Build in release mode
cargo build --release
```

## Tests

```bash
# Run all tests (requires GPU — tests gracefully skip if no adapter)
cargo test

# Run tests for a specific crate
cargo test -p rmesh-render
cargo test -p rmesh-trainable

# Run a specific test
cargo test -p rmesh-render test_center_view
```

## Python Extension

The `rmesh-python` crate builds a native Python module (`rmesh_wgpu`) via maturin + PyO3.

```bash
# From the repo root, activate the venv and build:
source .venv/bin/activate
cd crates/rmesh-python
maturin develop          # debug build
maturin develop --release  # optimized build
cd -
```

Verify the install:

```bash
python -c "from rmesh_wgpu import RMeshRenderer; print('OK')"
```

### Running the benchmark

```bash
source .venv/bin/activate
cd crates/rmesh-python && maturin develop --release && cd -
uv run tests/bench_backward.py
```

The benchmark tests forward and backward pass performance at various tet counts (200–10k vertices) at 512x512 resolution. Requires `scipy`, `torch`, and `numpy`.

## Viewer

### Desktop (`rmesh-viewer`)

```bash
cargo run -p rmesh-viewer --release -- <input.rmesh>
```

Supports `RMESH003` (compact chunked + 2D WebP face-texture atlases) and legacy `RMESH001`/`RMESH002` assets, 14-channel entry-face albedo/material/normal shading, HDRI + dynamic point/spot relighting, and a continuous **`Quality` (`0%–100%`)** slider driving the GPU Progressive Delaunay DAG `LodCut` pass.

Controls: left-drag to orbit, scroll to zoom, Escape to quit.

### Web & Smartphone Streaming (`rmesh-viewer-web`)

`rmesh-viewer-web` compiles to `wasm32-unknown-unknown` (WebGPU) and supports progressive HTTP `Range` (`206 Partial Content`) streaming of `RMESH003` assets:
- Probes the 32-byte header and manifest, renders the coarsest Tier 0 preview immediately, and streams refinement tiers and 2D WebP face-texture atlases in the background without interrupting camera orbit or lights.
- Automatically caps streamed tiers to stay within the GPU's `maxStorageBufferBindingSize` (with `Auto / Mobile / Desktop` budget presets) and supports 1-finger orbit + 2-finger pinch-zoom touch controls.

```bash
# Verify WASM build
cargo check -p rmesh-viewer-web --target wasm32-unknown-unknown
```

## Crate Overview

The codebase has three rendering pathways — see `CLAUDE.md` for a detailed walkthrough:

- **Interval shader** (`rmesh-render`, main) — the production renderer for the viewer and forward inference.
- **Mesh-style shader** (`rmesh-render`, old) — the original vertex/fragment + mesh-shader paths, kept for reference and viewer toggles.
- **Tile shader** (`rmesh-trainable`, trainable) — compute-based tiled forward + backward for training.

| Crate | Purpose |
|-------|---------|
| `rmesh-util` | Shared CPU/GPU types + WGSL utility shaders (math, SH, intersect) |
| `rmesh-sort` | GPU radix sort pipelines (basic & DRS), CPU fallback |
| `rmesh-tile` | Tile infrastructure (fill, ranges, scan, RTS prefix scan) |
| `rmesh-data` | `.rmesh` file loading, PCA decompression, circumsphere computation |
| `rmesh-render` | Interactive rendering: interval shader (main) + legacy mesh/HW raster paths |
| `rmesh-trainable` | Tile shader: compute-based tiled forward + backward + gradient accumulation |
| `rmesh-error` | Per-tet error statistics accumulation |
| `rmesh-train` | GPU-only training loop (forward + loss + backward + Adam) |
| `rmesh-dsm` | Deep shadow maps (power moments, per-light cubemap atlas) |
| `rmesh-compositor` | Opaque primitives + depth compositing with translucent volumes |
| `rmesh-pbd` | GPU XPBD distance-constraint solver for interactive vertex grabs |
| `rmesh-anim` | Animation clock, keyframe evaluation, glTF scene loader |
| `rmesh-interact` | Input handling, transform manipulators, vertex selection |
| `rmesh-viewer` | Interactive winit/wgpu viewer (orbit camera, egui UI) |
| `rmesh-viewer-web` | WebAssembly viewer |
| `rmesh-python` | PyO3/maturin bindings for Python/PyTorch |

## Python API

```python
from rmesh_wgpu import RMeshRenderer

renderer = RMeshRenderer(
    vertices,    # [N*3] f32
    indices,     # [M*4] u32
    sh_coeffs,   # [M*nc*3] f32
    densities,   # [M] f32
    color_grads,  # [M*3] f32
    circumdata,  # [M*4] f32 (cx, cy, cz, r^2)
    sh_degree,   # int (0-3)
    width, height,
)

image = renderer.forward(cam_pos, vp, inv_vp)       # [H, W, 4] f32
grads = renderer.backward(dl_d_image)                # dict of gradient arrays
loss  = renderer.train_step(cam_pos, vp, inv_vp,     # all-in-one GPU step
                            gt_image, lr_sh, lr_verts,
                            lr_dens, lr_grads, loss_type)
```

PyTorch integration via `rmesh_wgpu.autograd`:

```python
from rmesh_wgpu.autograd import RMeshModule

model = RMeshModule(vertices, indices, sh_coeffs, densities,
                    color_grads, circumdata, sh_degree, width, height)
image = model(cam_pos, vp, inv_vp)  # differentiable
```
