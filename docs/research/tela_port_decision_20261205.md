# tela → Mac 移植路線決策（2026-12-05）

依据：`tela_v041_streaming_audit.md`（tela @ v0.4.1，80 处 file:line FACT）、
`h3c_ssd_streaming_port_gap_20261204.md`（h3.c 差距审计，151 处 file:line FACT）。
标签：FACT = 两份审计的 file:line 证据；INFERENCE = 推理。

## 结论（DECISION）

**路线 (b)：把 tela 的「机制」移植进 h3.c 现有 C/Metal 引擎。直接整体移植 tela 到 Metal = 不可靠，放弃。**

### 否决直接移植 tela→Metal 的证据（FACT，tela 审计 §10）
1. tela 公开面虽是后端中立 C ABI（engine.h/w4a4_c.h），但 **744 处 `cudaStream_t` 穿线**整个执行体；63 个 `.cu` 热点 kernel 全部 CUDA/PTX 特化。
2. 其 INT4 快路径依赖 **`mma.sync m16n8k64 s4×s4` PTX（sm_89 专属，sm_90+ 已移除）**、W4A8 shared-mem unpack、NVFP4 CUTLASS SM120 atoms——Metal 没有对应物，等于重写全部 GEMM/attention kernel。
3. 其流式核心依赖 **CUDA Driver VMM（cuMemAddressReserve 同虚拟地址 map/unmap、零失效 park/restore）**；Metal 无「同 VA 换物理页」原语，此 trick 在 Metal 上不存在直接等价物（只能退化为 h3.c 已有的双槽换入模型，而 h3.c 已有）。
4. tela 的 INT4 checkpoint 是自家 **HSVDQuant+GPTQ 校准管线**产物；移植必须连校准/Hessian 管线一起搬。h3.c 已持有本机构成资产（GGUF IQ1_S fused matmul、convrot INT8、comfy int8 sidecar）——移植 tela 量化格式是另一个完整项目。
5. Mac 统一内存下 tela 的 PCIe 类技巧（MADV_HUGEPAGE pinned、cudaHostRegister、IOTLB、双缓冲 H2D  saturating PCIe）**无对应问题**；其「streaming」的本质（小常驻环 + 事件驱动预取 + 预算规划器）h3.c 的 SSD ring 已是同构雏形。

### 支持整合进 h3.c 的证据（FACT，h3.c 审计）
- h3.c 已有：同模型完整 Metal 引擎、逐 block SSD streaming（2-slot ping-pong，depth-1 prefetch，h3_dit.c:3463-3543）、IQ1_S 融合 1.56bpw GEMM（≈3.5 GiB 全 DiT，h3_gguf_metal.m）、INT8 tensor-core 快 kernel（h3_shaders.metal:2420-2958）、VAE 时域 chunk + 空域 tile、ffmpeg 管道、以及 R08/R09 逐层正确性 oracle 体系。
- 差距表（§9）全部可在 h3.c 内部以**局部增量**闭合，不需要重写引擎。

## tela trick → Mac/h3.c 映射表（移植价值分级）

| tela 机制 | Mac 等价 | h3.c 现状 | 判定 |
|---|---|---|---|
| 动态常驻规划器 pick_resident_blocks（budget−ctx−safety） | 对 `recommendedMaxWorkingSetSize` + Governor 余量计算 R∈[0..50] | 无预算仲裁器 | **P0 移植**（纯算法） |
| 事件驱动多槽 prefetch ring（计算/搬运重叠） | Shared MTLBuffer 双槽 + 并行 command queue，depth≥2 | depth-1 + 每 block join 屏障（~50 s/step 主因） | **P1 移植**（纯算法） |
| streaming × INT4 融合 GEMM 叠加 | IQ1_S/convrot-INT8 权重进 SSD ring，kernel 内反量化 | 互斥（h3_dit.c:2095-2103）——**核心差距** | **P1 移植**（用 h3.c 自有量化格式） |
| interval-coloring 单一 arena（消碎片） | 单一 Shared 大 buffer + 偏移规划（bump 对偶计/分配可 1:1 搬） | 每 tensor 一个 MTLBuffer | **P2 移植**（纯算法） |
| MultiDiffusion 时间窗口（flat-VRAM 长片） | 同算法照搬（win_t、三角权重累加、宿主常驻累加器） | 完全缺失 | **P2 移植**（纯算法） |
| DiT heap park 给 TE/VAE 让位（时分互斥） | 阶段间释放/重载入 DiT buffer（Mac 无需 D2H 快照——权重本在 SSD/mmap） | preview 路径 9 GiB VAE decoder 常驻跨整个 denoise（h3.c:1641-1657 = 全 pipeline 峰值） | **P1 移植**（预算仲裁连带） |
| chunk 解码 → 直接管道 ffmpeg（宿主不攒全片 RGB） | 同 | 已攒 ~3.3 GB float RGB 在 RAM（h3_video_vae.c:1096-1103），ffmpeg 管道已存在 | **P0 移植**（接线工程） |
| pi-H3 1.5 DWD 绕过 2.4B Video VAE | 8-block int8 latent→像素头 + 2-slot 时间环（O(1)） | 缺失 | **P3 移植**（需新 Metal kernel，风险最高，排后） |
| pinned hugepage / cudaHostRegister / PCIe 双缓冲上传 | 无对应问题（UMA 无 H2D） | — | 不移植 |
| VMM 同 VA park/restore | 无等价原语；由 mmap 权重 + 小 ring 常驻达成同等效果 | h3.c 模型已近似 | 不移植（目标达成路径不同） |

## 2/4/6/8 GB 分级定义（Mac 语义，INFERENCE→待实测）
CUDA 的 6 GB VRAM ≠ Mac 6 GB（用户红线）。Mac 侧预算对象 = **进程 wired+resident 峰值 + swap 增量**（Governor 计量口径），且必须含 TE+VAE+中间张量全 pipeline（tela 的 budget 亦覆盖 DiT+TE+VAE，text_encoder.md:48-51）。阶梯目标：8 GB（streamed INT8 DiT ring + TE 流式 + VAE chunk-pipe）→ 4 GB（+IQ1_S、窗口化 denoise）→ 2 GB（+DWD 免 VAE、逐 block admit）→ 更低。每级以实测全 pipeline 峰值验收，不套用 tela 的 GiB 数字。

## 实施顺序（决策后自主执行）
- **P0**（低风险、快收益）：a) VAE chunk→ffmpeg 直管道（去 3.3 GB 宿主累积）；b) 预算仲裁器 v0（R 常驻数 = f(Governor /admit 余量, working-set 上限)）。
- **P1**：streaming×INT8 叠加 + prefetch depth-2 事件化（目标把 50 s/step 压到 <10 s/step 且常驻 <2 GiB）；DiT 阶段间 park。
- **P2**：arena/bump 分配层、MultiDiffusion 窗口（124 帧正式配方先做单窗正确性，再做多窗 blend）。
- **P3**：DWD 头（pi-H3 1.5 int8_convrot adapter 已在 tela 文档给出获取路径；与 convrot sidecar 机制同源）。
- 每步： Governor /admit → CPU-only 对拍先行（沿用 R08 oracle 方法）→ 实机 GPU 验收 → 证据落盘 + commit。正确性红线：不得以 CPU 模拟冒充完整引擎 PASS。

## 遗留声明
- tela 的 6 GB/速率数字来自其 HF metrics 文档（审计 §11：机制链路码内接线的 FACT，速率属文档宣称未复测）。
- 本决策不改动 Strata（8080 保护令遵守：全程 CPU-only 源码审计 + git）。
