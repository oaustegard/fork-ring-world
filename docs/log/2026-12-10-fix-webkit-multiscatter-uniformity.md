# 2026-12-10 — Fix: `atmo-hifi ms` fails to compile on WebKit (Safari, every iOS browser)

**Agent:** `[claude-code muninn]`, outside contributor (Oskar Austegard's fork)
**Branch:** `claude/fix-webkit-multiscatter-uniformity`

## Problem
On WebKit the multi-scatter LUT shader (`buildMultiScatter` in
`packages/render/src/atmosphere-hifi/lut-shaders.ts`) is rejected at shader module creation:

```
372:2: call to 'workgroupBarrier' requires uniform control flow
```

so `atmosphere-hifi` drops out of the pass list on Safari and on every iOS browser, Chrome
on iOS included (it is WebKit underneath). Tint and naga accept the shader.

## Root cause
WebKit treats `textureDimensions()` of a **storage** texture as non-uniform. The shader
returns early on `wg.x >= dim.x || wg.y >= dim.y` with `dim = textureDimensions(msOut)`
(`texture_storage_2d`), and the `workgroupBarrier()` after that return then fails WebKit's
uniformity analysis. The WGSL spec treats both `workgroup_id` and `textureDimensions` as
uniform, so this is WebKit being stricter than the spec.

Minimal cases compiled on an iPhone (iOS 27.2.1, Chrome iOS 158 = WebKit), each an early
`return` followed by `workgroupBarrier()`:

| Early-return condition | WebKit |
|---|---|
| `workgroup_id.x >= 4u` | compiles |
| `textureDimensions(texture_2d)` | compiles |
| `textureDimensions(texture_storage_2d)` | **rejected** |
| `workgroup_id` vs `textureDimensions(texture_storage_2d)` (this shader) | **rejected** |
| uniform-buffer value, nested non-uniform `if` before a uniform `return`, `\|\|` condition | compiles |

## Fix
Remove the bounds-check early return. `pass.ts` dispatches `msSize × msSize` workgroups,
the size of `msOut`, so the check never fires, and an out-of-bounds `textureStore` is
discarded by WebGPU anyway. Added a guard test in `guards.test.ts` so the return does not
come back.

## Verification
- Replayed every GPU object the mobile path creates (71 shader modules, 169 pipelines, 173
  textures, recorded from the live build in iPhone emulation) on an iPhone through WebGPU:
  before the fix 70/71 modules and 168/169 pipelines compiled, the failure being
  `atmo-hifi ms`; the fixed shader compiles there.
- The 82 distinct modules the live site builds (f32 and f16 variants) all validate with
  naga 31.0.1; the fixed shader still compiles in headless Chromium (Tint).
- `pnpm check` **not run**: the contributor's environment could not install the workspace
  dependencies. Please run it before merging.

## Also seen, not fixed here
`/assets/worklet-*.ts` (23 files) are served as raw TypeScript (`import ... from './engine.ts'`)
with `content-type: video/mp2t` and `nosniff`, so the audio worklets that load them cannot
start in any browser.
