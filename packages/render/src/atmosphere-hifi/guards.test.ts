// Regression unit tests for atmosphere-hifi WGSL UB guards, sync pipeline fallbacks,
// isolated destroy()/retire()/pass.end() cleanup, prototype condition key safety, and
// copyBufferToBuffer readback recovery (#1966).
import { emptyViewState, type FrameContext, type RingSpec } from '@arcward/core';
import { describe, expect, it, vi } from 'vitest';
import { debugRing } from '../debug/ring.ts';
import applyWgsl from './apply.wgsl?raw';
import {
  AtmosphereHifiApplyPass,
  buildHifiApplyShaderWgsl,
  HIFI_APPLY_SHADER_WGSL,
} from './apply-pass.ts';
import commonWgsl from './common.wgsl?raw';
import froxelWgsl from './froxel.wgsl?raw';
import hifiSkyWgsl from './hifi-sky.wgsl?raw';
import { buildHifiSkyShaderWgsl, HIFI_SKY_SHADER_WGSL, HifiSkyPass } from './hifi-sky-pass.ts';
import { HIFI_MS_SHADER_WGSL, HIFI_SKYVIEW_SHADER_WGSL } from './lut-shaders.ts';
import { AtmosphereHifiPass } from './pass.ts';
import { DeferredTextureRetirer } from './retire.ts';
import skylightWgsl from './skylight.wgsl?raw';

function stubWebGpuGlobals(): void {
  const g = globalThis as Record<string, unknown>;
  g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  g.GPUBufferUsage ??= { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 };
  g.GPUTextureUsage ??= { COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8 };
  g.GPUMapMode ??= { READ: 1 };
}

describe('atmosphere-hifi WGSL and lifecycle guards (#1966)', () => {
  it('keeps the multi-scatter barrier in uniform control flow for WebKit', () => {
    // WebKit (Safari, and every iOS browser) treats textureDimensions() of a storage texture
    // as non-uniform, so an early return on it before workgroupBarrier() fails to compile there
    // ("call to 'workgroupBarrier' requires uniform control flow"). Tint and naga accept it.
    expect(HIFI_MS_SHADER_WGSL).not.toContain('if (wg.x >= dim.x || wg.y >= dim.y)');
    expect(HIFI_MS_SHADER_WGSL).toContain('workgroupBarrier();');
  });

  it('eliminates eager-select 0/0, vacuum-wall smoothstep(0,0), atan2(0,0), and zero-dim WGSL UBs', () => {
    // lut-shaders: safeExt guards division inside select() in both multi-scatter and sky-view.
    expect(HIFI_MS_SHADER_WGSL).toContain('let safeExt = max(med.totalExt, vec3<f32>(1e-12));');
    expect(HIFI_MS_SHADER_WGSL).not.toContain('/ med.totalExt,');
    expect(HIFI_SKYVIEW_SHADER_WGSL).toContain(
      'let safeExt = max(med.totalExt, vec3<f32>(1e-12));',
    );
    expect(HIFI_SKYVIEW_SHADER_WGSL).not.toContain('/ med.totalExt,');

    // hifi-sky: non-eager vacuum rim-wall branch and clamped overview max mip.
    expect(hifiSkyWgsl).toContain('if (airOverR > 1e-12)');
    expect(hifiSkyWgsl).toContain('max(sky.overview.z, 0.0)');

    // skylight: R <= 0 guard and non-eager atan2(0, 0) guard.
    expect(skylightWgsl).toContain('if (R <= 0.0 || a <= 1e-12)');
    expect(skylightWgsl).toContain('atan2(qx, select(1.0, -qz, qOk))');

    // common & apply: safe texel dims, non-negative airThickness clamp, and depthDims <= 0 guard.
    expect(commonWgsl).toContain('let safeSize = max(texSize, 1.0);');
    expect(commonWgsl).toContain('let safeAir = max(airThicknessM, 0.0);');
    expect(commonWgsl).toContain(
      'let safeDim = max(vec2<f32>(textureDimensions(skyViewTex, 0)), vec2<f32>(1.0));',
    );
    expect(applyWgsl).toContain('if (depthDims.x <= 0 || depthDims.y <= 0)');
  });

  it('isolates throwing texture destroy() calls in DeferredTextureRetirer.flushFrame() and drain()', () => {
    const destroyed: string[] = [];
    const mkTex = (label: string, throws: boolean): GPUTexture =>
      ({
        destroy() {
          destroyed.push(label);
          if (throws) throw new Error(`${label} destroy failed`);
        },
      }) as unknown as GPUTexture;

    const retirer = new DeferredTextureRetirer();
    retirer.retire(mkTex('t1', true));
    retirer.retire(mkTex('t2', false));
    retirer.flushFrame(); // promotes to #prev
    retirer.retire(mkTex('t3', true));
    retirer.retire(mkTex('t4', false));

    // flushFrame must destroy t2 even though t1 throws, and still promote t3/t4.
    expect(() => retirer.flushFrame()).not.toThrow();
    expect(destroyed).toEqual(['t1', 't2']);

    // drain must destroy t4 even though t3 throws, and clear both queues.
    expect(() => retirer.drain()).not.toThrow();
    expect(destroyed).toEqual(['t1', 't2', 't3', 't4']);
  });

  it('supports sync pipeline fallbacks, rejects prototype condition keys, isolates destroy()/pass.end() throws, and does not latch readbackPending on copyBufferToBuffer throw', async () => {
    stubWebGpuGlobals();
    const ring = debugRing();
    const destroyed: string[] = [];
    const skyUniformWrites: Float32Array[] = [];
    let syncRenderPipes = 0;
    let syncComputePipes = 0;

    const syncDevice = {
      limits: { maxTextureDimension2D: 8192 },
      createBuffer: (desc: GPUBufferDescriptor) => ({
        label: desc.label ?? 'buf',
        destroy() {
          destroyed.push(desc.label ?? 'buf');
          if (desc.label === 'atmo-hifi uniforms' || desc.label === 'hifi-sky uniforms') {
            throw new Error(`${desc.label} destroy boom`);
          }
        },
        mapAsync: vi.fn(async () => {}),
        getMappedRange: vi.fn(() => new ArrayBuffer(64)),
        unmap: vi.fn(),
      }),
      createTexture: (desc: GPUTextureDescriptor) => ({
        label: desc.label ?? 'tex',
        createView: () => ({}) as GPUTextureView,
        destroy() {
          destroyed.push(desc.label ?? 'tex');
          if (desc.label === 'hifi-sky overview albedo' || desc.label === 'atmo-hifi trans') {
            throw new Error(`${desc.label} destroy boom`);
          }
        },
      }),
      createSampler: () => ({}) as GPUSampler,
      createShaderModule: () => ({}) as GPUShaderModule,
      createBindGroupLayout: () => ({}) as GPUBindGroupLayout,
      createPipelineLayout: () => ({}) as GPUPipelineLayout,
      createRenderPipeline: () => {
        syncRenderPipes += 1;
        return {} as GPURenderPipeline;
      },
      createComputePipeline: () => {
        syncComputePipes += 1;
        return {} as GPUComputePipeline;
      },
      createBindGroup: () => ({}) as GPUBindGroup,
      queue: {
        writeBuffer(
          buf: { label?: string },
          _off: number,
          src: ArrayBufferLike,
          byteOff = 0,
          byteLen?: number,
        ) {
          if (buf.label === 'hifi-sky uniforms') {
            skyUniformWrites.push(new Float32Array(src, byteOff, (byteLen ?? 256) / 4).slice());
          }
        },
        writeTexture() {},
        onSubmittedWorkDone: vi.fn(async () => {}),
      },
    } as unknown as GPUDevice;

    const prepare = new AtmosphereHifiPass();
    const apply = new AtmosphereHifiApplyPass(prepare);
    const sky = new HifiSkyPass(prepare);
    await prepare.init(syncDevice, ring);
    await apply.init(syncDevice, ring);
    await sky.init(syncDevice, ring);
    expect(syncComputePipes).toBe(5);
    expect(syncRenderPipes).toBe(6);

    // 1. copyBufferToBuffer throw must NOT latch #readbackPending = true forever.
    let failCopy = true;
    let copyAttempts = 0;
    const makePrepareCtx = (): FrameContext =>
      ({
        device: syncDevice,
        encoder: {
          beginComputePass: () => ({
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          }),
          copyBufferToBuffer() {
            copyAttempts += 1;
            if (failCopy) throw new Error('copyBufferToBuffer transient failure');
          },
        } as unknown as GPUCommandEncoder,
        frameUniforms: {} as GPUBuffer,
        colorView: { tag: 'c' } as unknown as GPUTextureView,
        depthView: { tag: 'd' } as unknown as GPUTextureView,
        width: 1280,
        height: 720,
        quality: 'high',
        timeS: 1,
        dtS: 1 / 60,
        frameIndex: 1,
        origin: { absS: 0, ts0: 0, s: 0, u: 0, h: 0 },
        view: emptyViewState(),
        ring,
      }) as unknown as FrameContext;

    expect(() => prepare.encode(makePrepareCtx())).toThrow(/copyBufferToBuffer transient failure/);
    expect(copyAttempts).toBe(1);
    failCopy = false;
    prepare.setDials({ archBrightness: 1.5 }); // mark skylight dirty again
    expect(() => prepare.encode(makePrepareCtx())).not.toThrow();
    expect(copyAttempts).toBe(2);

    // 2. ApplyPass clears color attachment view even if pass.end() throws.
    let applyDesc: GPURenderPassDescriptor | undefined;
    const applyThrowCtx = {
      ...makePrepareCtx(),
      encoder: {
        beginRenderPass(desc: GPURenderPassDescriptor) {
          applyDesc = desc;
          return {
            setPipeline() {},
            setBindGroup() {},
            draw() {},
            end() {
              throw new Error('apply pass.end() boom');
            },
          };
        },
      } as unknown as GPUCommandEncoder,
    } as unknown as FrameContext;
    expect(() => apply.encode(applyThrowCtx)).toThrow(/apply pass\.end\(\) boom/);
    expect(Array.from(applyDesc?.colorAttachments ?? [])[0]?.view).toBeUndefined();

    // 3. HifiSkyPass rejects prototype condition key ('toString'), sanitizes NaN starRgb/luminositySun,
    //    and clears both color & depth views when pass.end() throws.
    let skyDesc: GPURenderPassDescriptor | undefined;
    const badRing: RingSpec = {
      ...ring,
      condition: 'toString' as unknown as RingSpec['condition'],
      star: {
        ...ring.star,
        luminositySun: Number.NaN,
        colorRGB: [Number.NaN, Number.POSITIVE_INFINITY, -5],
      },
    };
    const skyThrowCtx = {
      ...makePrepareCtx(),
      ring: badRing,
      encoder: {
        beginRenderPass(desc: GPURenderPassDescriptor) {
          skyDesc = desc;
          return {
            setPipeline() {},
            setBindGroup() {},
            draw() {},
            end() {
              throw new Error('hifi-sky pass.end() boom');
            },
          };
        },
      } as unknown as GPUCommandEncoder,
    } as unknown as FrameContext;
    expect(() => sky.encode(skyThrowCtx)).toThrow(/hifi-sky pass\.end\(\) boom/);
    expect(skyUniformWrites[0]?.[19]).toBe(0.5);
    expect(Number.isFinite(skyUniformWrites[0]?.[36])).toBe(true);
    expect(Number.isFinite(skyUniformWrites[0]?.[37])).toBe(true);
    expect(Number.isFinite(skyUniformWrites[0]?.[38])).toBe(true);
    expect(Array.from(skyDesc?.colorAttachments ?? [])[0]?.view).toBeUndefined();
    expect(skyDesc?.depthStencilAttachment?.view).toBeUndefined();

    // 4. Isolated destroy() releases all remaining textures/buffers even when earlier destroy() calls throw.
    expect(() => sky.destroy()).not.toThrow();
    expect(() => apply.destroy()).not.toThrow();
    expect(() => prepare.destroy()).not.toThrow();
    expect(destroyed).toContain('hifi-sky overview heights');
    expect(destroyed).toContain('atmo-hifi froxel 3d');
  });

  it('specializes HifiSky surface lighting, hoists LUT U-coords, and keeps starfield integer thresholds', () => {
    expect(hifiSkyWgsl).toContain('if (HSKY_LIGHT_KIND == 1u)');
    expect(hifiSkyWgsl).toContain('if (HSKY_LIGHT_KIND == 0u)');
    expect(hifiSkyWgsl).toContain('if (HSKY_LIGHT_KIND == 2u)');
    expect(hifiSkyWgsl).toContain('0xfdf3b580u');
    expect(hifiSkyWgsl).toContain('0xfed91681u');
    expect(hifiSkyWgsl).toContain('if (glareBase <= 0.0 && cosStar <= cos(');
    expect(HIFI_MS_SHADER_WGSL).toContain('hifiSampleTransPreU(');
    expect(HIFI_SKYVIEW_SHADER_WGSL).toContain('hifiSampleMsPreU(');
    expect(commonWgsl).toContain('fn hifiSampleTransPreU(');
    expect(commonWgsl).toContain('fn hifiSampleMsPreU(');
  });

  it('dispatches 4x4 froxel workgroups, hoists invariants, and keeps bit-exact hash/glare fast paths', async () => {
    expect(froxelWgsl).toContain('@compute @workgroup_size(4, 4, 1)');
    expect(froxelWgsl).toContain('let sliceScale = u.slab1.w * invDenom * invDenom;');
    expect(froxelWgsl).toContain('let activeShafts = useShafts && shaftBlend > 0.0;');
    expect(hifiSkyWgsl).toContain('const VNOISE_Z: u32 =');
    expect(hifiSkyWgsl).toContain('let seedBias = seed *');
    expect(hifiSkyWgsl).toContain('if (skyCover >= 0.85 || starWeight <= lo1)');
    expect(hifiSkyWgsl).toContain('if (cosStar <= 0.985 && starAlpha <= 0.008)');
    expect(hifiSkyWgsl).toContain('let farTheta = min(effAlpha * 48.0, HSKY_PI);');
    expect(hifiSkyWgsl).toContain('if (cosStar <= min(0.985, farCos))');
    expect(hifiSkyWgsl).not.toContain('select(hskyFastAcos(');

    stubWebGpuGlobals();
    const dispatches: Array<[number, number, number]> = [];
    const device = {
      createBuffer: ({ label }: { label?: string }) => ({ label, destroy() {} }),
      createTexture: ({ label }: { label?: string }) => ({
        label,
        createView: () => ({}),
        destroy() {},
      }),
      createSampler: () => ({}),
      createBindGroupLayout: () => ({}),
      createPipelineLayout: () => ({}),
      createBindGroup: () => ({}),
      createShaderModule: () => ({}),
      createComputePipelineAsync: async ({ label }: { label?: string }) => ({ label }),
      queue: { writeBuffer() {}, onSubmittedWorkDone: async () => {} },
    } as unknown as GPUDevice;

    const ring = debugRing();
    const pass = new AtmosphereHifiPass();
    await pass.init(device, ring);
    const ctx = {
      device,
      encoder: {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(x: number, y = 1, z = 1) {
              dispatches.push([x, y, z]);
            },
            end() {},
          };
        },
        copyBufferToBuffer() {},
      } as unknown as GPUCommandEncoder,
      frameUniforms: {} as GPUBuffer,
      colorView: {} as GPUTextureView,
      depthView: {} as GPUTextureView,
      width: 1280,
      height: 720,
      quality: 'high' as const,
      timeS: 1,
      dtS: 1 / 60,
      frameIndex: 1,
      origin: { absS: 0, ts0: 0, s: 0, u: 0, h: 0 },
      view: emptyViewState(),
      ring,
    } as unknown as FrameContext;
    pass.encode(ctx);
    // Hero high tier uses 32x16 froxels -> ceil(32/4)=8, ceil(16/4)=4 workgroups.
    expect(dispatches.at(-1)).toEqual([8, 4, 1]);
    pass.destroy();
  });

  it('enables shader-f16 aliases conditionally with f32 fallback and specializes HSKY_IS_CAPPED (#736)', async () => {
    const applyF32 = buildHifiApplyShaderWgsl(false);
    const applyF16 = buildHifiApplyShaderWgsl(true);
    expect(HIFI_APPLY_SHADER_WGSL).toBe(applyF32);
    expect(applyF32).toContain('alias ff16 = f32;');
    expect(applyF32).not.toContain('enable f16;');
    expect(applyF16).toContain('enable f16;');
    expect(applyF16).toContain('alias ff16 = f16;');

    const skyF32 = buildHifiSkyShaderWgsl(false);
    const skyF16 = buildHifiSkyShaderWgsl(true);
    expect(HIFI_SKY_SHADER_WGSL).toBe(skyF32);
    expect(skyF32).toContain('alias ff16 = f32;');
    expect(skyF32).toContain('override HSKY_IS_CAPPED: u32 = 2u;');
    expect(skyF32).not.toContain('enable f16;');
    expect(skyF16).toContain('enable f16;');
    expect(skyF16).toContain('alias ff16 = f16;');
    // Neither body may contain literal `h` suffixes because the same WGSL compiles in f32 fallback.
    expect(applyWgsl).not.toMatch(/\b\d+(?:\.\d+)?h\b/);
    expect(hifiSkyWgsl).not.toMatch(/\b\d+(?:\.\d+)?h\b/);

    stubWebGpuGlobals();
    const g = globalThis as Record<string, unknown>;
    g.GPUBufferUsage = {
      ...(g.GPUBufferUsage as Record<string, number>),
      VERTEX: 32,
      INDEX: 16,
      COPY_DST: 8,
      UNIFORM: 64,
    };
    g.GPUTextureUsage = {
      ...(g.GPUTextureUsage as Record<string, number>),
      COPY_DST: 2,
      TEXTURE_BINDING: 4,
      RENDER_ATTACHMENT: 16,
    };

    const runInitCheck = async (hasF16: boolean, capped: boolean) => {
      const shaderCodes: Record<string, string> = {};
      const skyConsts: Array<Record<string, number>> = [];
      const device = {
        features: { has: (f: string) => f === 'shader-f16' && hasF16 },
        limits: { maxTextureDimension2D: 4096 },
        createBuffer: ({ label }: { label?: string }) => ({ label, destroy() {} }),
        createTexture: ({ label }: { label?: string }) => ({
          label,
          createView: () => ({}),
          destroy() {},
        }),
        createSampler: () => ({}),
        createBindGroupLayout: () => ({}),
        createPipelineLayout: () => ({}),
        createBindGroup: () => ({}),
        createShaderModule: ({ label, code }: { label?: string; code: string }) => {
          if (label) shaderCodes[label] = code;
          return { label };
        },
        createRenderPipelineAsync: async (desc: {
          label?: string;
          fragment?: { constants?: Record<string, number> };
        }) => {
          if (desc.label?.startsWith('hifi-sky ') && desc.fragment?.constants) {
            skyConsts.push(desc.fragment.constants);
          }
          return { label: desc.label };
        },
        queue: { writeBuffer() {}, writeTexture() {} },
      } as unknown as GPUDevice;

      const ring: RingSpec = {
        ...debugRing(),
        ends: capped ? 'caps' : 'rim',
      };
      const apply = new AtmosphereHifiApplyPass();
      const sky = new HifiSkyPass();
      await apply.init(device, ring);
      await sky.init(device, ring);
      apply.destroy();
      sky.destroy();
      return { shaderCodes, skyConsts };
    };

    const withF16 = await runInitCheck(true, true);
    expect(withF16.shaderCodes['atmo-hifi apply']).toContain('enable f16;');
    expect(withF16.shaderCodes['hifi-sky']).toContain('enable f16;');
    expect(withF16.skyConsts).toHaveLength(4);
    expect(withF16.skyConsts.every((c) => c.HSKY_IS_CAPPED === 1)).toBe(true);

    const withoutF16 = await runInitCheck(false, false);
    expect(withoutF16.shaderCodes['atmo-hifi apply']).toContain('alias ff16 = f32;');
    expect(withoutF16.shaderCodes['atmo-hifi apply']).not.toContain('enable f16;');
    expect(withoutF16.shaderCodes['hifi-sky']).toContain('alias ff16 = f32;');
    expect(withoutF16.shaderCodes['hifi-sky']).not.toContain('enable f16;');
    expect(withoutF16.skyConsts).toHaveLength(4);
    expect(withoutF16.skyConsts.every((c) => c.HSKY_IS_CAPPED === 0)).toBe(true);
  });

  it('parallelizes MultiScatter 64-dir reduction, gates HIFI_APPLY_HW_DEPTH, and skips inner arch shading on transparent window strips (#736)', async () => {
    expect(HIFI_MS_SHADER_WGSL).toContain('@compute @workgroup_size(64, 1, 1)');
    expect(HIFI_MS_SHADER_WGSL).toContain('workgroupBarrier();');
    expect(applyWgsl).toContain('override HIFI_APPLY_HW_DEPTH: bool = false;');
    expect(applyWgsl).toContain('if (!HIFI_APPLY_HW_DEPTH && depth <= 0.0)');
    expect(hifiSkyWgsl).toContain('if (fract(fract(sNorm) * bandPairs) < 0.5)');

    stubWebGpuGlobals();
    const dispatches: Array<[number, number, number]> = [];
    const device = {
      createBuffer: ({ label }: { label?: string }) => ({ label, destroy() {} }),
      createTexture: ({ label }: { label?: string }) => ({
        label,
        createView: () => ({}),
        destroy() {},
      }),
      createSampler: () => ({}),
      createBindGroupLayout: () => ({}),
      createPipelineLayout: () => ({}),
      createBindGroup: () => ({}),
      createShaderModule: () => ({}),
      createComputePipelineAsync: async ({ label }: { label?: string }) => ({ label }),
      queue: { writeBuffer() {}, onSubmittedWorkDone: async () => {} },
    } as unknown as GPUDevice;

    const ring = debugRing();
    const pass = new AtmosphereHifiPass();
    await pass.init(device, ring);
    const ctx = {
      device,
      encoder: {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(x: number, y = 1, z = 1) {
              dispatches.push([x, y, z]);
            },
            end() {},
          };
        },
        copyBufferToBuffer() {},
      } as unknown as GPUCommandEncoder,
      frameUniforms: {} as GPUBuffer,
      colorView: {} as GPUTextureView,
      depthView: {} as GPUTextureView,
      width: 1280,
      height: 720,
      quality: 'high' as const,
      timeS: 1,
      dtS: 1 / 60,
      frameIndex: 1,
      origin: { absS: 0, ts0: 0, s: 0, u: 0, h: 0 },
      view: emptyViewState(),
      ring,
    } as unknown as FrameContext;
    pass.encode(ctx);
    // Index 0 = transmittance (32x8), index 1 = multi-scatter (32x32 workgroups of 64 dirs).
    expect(dispatches[1]).toEqual([32, 32, 1]);
    pass.destroy();
  });

  it('guards Metal 3 fast-math NaN/HDR in apply & hifi-sky WGSL, runs with zero global WebGPU stubs, falls back from f16 to f32, applies standalone dynres viewport, and skips steady-state reducedMotion uploads', async () => {
    // 1. Metal-3-fast-math-safe ordered-comparison NaN & HDR guards in apply.wgsl and hifi-sky.wgsl.
    expect(applyWgsl).toContain('rawFroxel.rgb >= vec3<f32>(0.0)');
    expect(applyWgsl).toContain('rawTotalRgb >= vec3<f32>(0.0)');
    expect(hifiSkyWgsl).toContain('col >= vec3<f32>(0.0)');
    expect(hifiSkyWgsl).toContain('42.0 / max(peak, 1e-4)');

    // 2. Remove all global WebGPU enums to prove zero bare GPU* references across all 3 passes.
    const g = globalThis as Record<string, unknown>;
    const saved = {
      GPUShaderStage: g.GPUShaderStage,
      GPUBufferUsage: g.GPUBufferUsage,
      GPUTextureUsage: g.GPUTextureUsage,
      GPUMapMode: g.GPUMapMode,
    };
    delete g.GPUShaderStage;
    delete g.GPUBufferUsage;
    delete g.GPUTextureUsage;
    delete g.GPUMapMode;

    try {
      const viewports: Array<[number, number, number, number, number, number]> = [];
      let totalWrites = 0;
      const device = {
        features: new Set<string>(['shader-f16']),
        limits: { maxTextureDimension2D: 4096 },
        createBuffer: ({ label }: { label?: string }) => ({ label, destroy() {} }),
        createTexture: ({ label }: { label?: string }) => ({
          label,
          createView: () => ({}),
          destroy() {},
        }),
        createSampler: () => ({}),
        createBindGroupLayout: () => ({}),
        createPipelineLayout: () => ({}),
        createBindGroup: () => ({}),
        createShaderModule: (desc: GPUShaderModuleDescriptor) =>
          ({
            label: desc.label,
            isF16: desc.code.includes('enable f16;'),
          }) as unknown as GPUShaderModule,
        createComputePipelineAsync: async ({ label }: { label?: string }) => ({ label }),
        createRenderPipeline: () => ({}) as GPURenderPipeline,
        createRenderPipelineAsync: async (desc: GPURenderPipelineDescriptor) => {
          const mod = desc.vertex.module as unknown as { isF16?: boolean };
          if (mod.isF16) throw new Error('simulated f16 compile failure');
          return {} as GPURenderPipeline;
        },
        queue: {
          writeBuffer() {
            totalWrites++;
          },
          writeTexture() {},
          onSubmittedWorkDone: async () => {},
        },
      } as unknown as GPUDevice;

      const ring = debugRing();
      const prepare = new AtmosphereHifiPass({ reducedMotion: true });
      const sky = new HifiSkyPass(prepare, { reducedMotion: true });
      const apply = new AtmosphereHifiApplyPass(prepare);
      await prepare.init(device, ring);
      await sky.init(device, ring);
      await apply.init(device, ring);

      // Rejected f16 compile falls back cleanly to f32 across both render passes.
      expect(sky.usingF16).toBe(false);
      expect(sky.lastUsedF16).toBe(false);
      expect(apply.usingF16).toBe(false);
      expect(apply.lastUsedF16).toBe(false);
      expect(prepare.reducedMotion).toBe(true);
      expect(sky.reducedMotion).toBe(true);

      const makeCtx = (timeS: number) =>
        ({
          device,
          encoder: {
            beginComputePass: () => ({
              setPipeline() {},
              setBindGroup() {},
              dispatchWorkgroups() {},
              end() {},
            }),
            beginRenderPass: () => ({
              setViewport(x: number, y: number, w: number, h: number, mn: number, mx: number) {
                viewports.push([x, y, w, h, mn, mx]);
              },
              setScissorRect() {},
              setPipeline() {},
              setBindGroup() {},
              draw() {},
              end() {},
            }),
            copyBufferToBuffer() {},
          } as unknown as GPUCommandEncoder,
          frameUniforms: {} as GPUBuffer,
          colorView: {} as GPUTextureView,
          depthView: {} as GPUTextureView,
          width: 1280,
          height: 720,
          targets: { internalWidth: 640, internalHeight: 360 },
          quality: 'high' as const,
          timeS,
          dtS: 1 / 60,
          frameIndex: 1,
          origin: { absS: 0, ts0: 0, s: 0, u: 0, h: 0 },
          view: { ...emptyViewState(), timeS },
          ring,
        }) as unknown as FrameContext;

      // Frame 1 uploads uniforms and applies 5-arg TAA dynres viewport on standalone sky & apply passes.
      prepare.encode(makeCtx(100));
      sky.encode(makeCtx(100));
      apply.encode(makeCtx(100));
      expect(prepare.lastUploadedBytes).toBeGreaterThan(0);
      expect(sky.lastUploadedBytes).toBe(256);
      expect(viewports).toEqual([
        [0, 0, 640, 360, 0, 1],
        [0, 0, 640, 360, 0, 1],
      ]);

      // Frame 2 (+3600 s under reducedMotion) performs 0 total uniform writes across prepare & sky!
      const writesBeforeSteady = totalWrites;
      prepare.encode(makeCtx(3700));
      sky.encode(makeCtx(3700));
      expect(prepare.lastUploadedBytes).toBe(0);
      expect(sky.lastUploadedBytes).toBe(0);
      expect(totalWrites - writesBeforeSteady).toBe(0);

      // Disabling reducedMotion resumes live time evolution and uploads updated uniforms.
      prepare.setReducedMotion(false);
      sky.setReducedMotion(false);
      prepare.encode(makeCtx(3700));
      sky.encode(makeCtx(3700));
      expect(prepare.lastUploadedBytes).toBeGreaterThan(0);
      expect(sky.lastUploadedBytes).toBe(256);

      apply.destroy();
      sky.destroy();
      prepare.destroy();
      expect(sky.lastUploadedBytes).toBe(0);
      expect(sky.lastUsedF16).toBe(false);
      expect(apply.lastUsedF16).toBe(false);
      expect(prepare.lastUploadedBytes).toBe(0);
    } finally {
      if (saved.GPUShaderStage !== undefined) g.GPUShaderStage = saved.GPUShaderStage;
      if (saved.GPUBufferUsage !== undefined) g.GPUBufferUsage = saved.GPUBufferUsage;
      if (saved.GPUTextureUsage !== undefined) g.GPUTextureUsage = saved.GPUTextureUsage;
      if (saved.GPUMapMode !== undefined) g.GPUMapMode = saved.GPUMapMode;
    }
  });
});
