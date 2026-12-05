# tela v0.4.1 低顯存 Streaming 源碼審計

- Repo: `/Users/cyliu99/tools/tela` @ tag `v0.4.1` (commit `cff98e1`)
- 方法: 純源碼閱讀（無 GPU 執行），FACT = 帶 file:line 引用；INFERENCE = 推斷。
- 日期: 2026-12-05

(Sections appended incrementally below.)

## 1) 權重載入路徑

### 1.1 safetensors 讀取 = mmap，非 pre-read
- **FACT** `native/src/core/os.cpp:126-187` `MappedFile::MappedFile`: POSIX 路徑用 `::open(O_RDONLY|O_CLOEXEC)` + `::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0)` (os.cpp:177)，fd 立即 close (os.cpp:179)。Windows 用 `CreateFileMappingW`/`MapViewOfFile` (os.cpp:143-149)。即 checkpoint 以 **read-only file-backed mmap** 進入地址空間，頁面按需由 OS page cache 供給（SSD→page cache→copy），沒有全檔 pre-read 進 heap。
- **FACT** `native/src/core/safetensors.cpp:74-128` `Safetensors::Safetensors`: 直接對 mmap 位址解析 8-byte header length + JSON header (`nlohmann::ordered_json::parse` 於 mmap 指針範圍，safetensors.cpp:85-86)，每個 tensor 存 `TensorView{dtype, shape, data=map+offset, bytes}` (safetensors.cpp:108-124)。**零拷貝**：TensorView 指針直接落在 mmap 區內。
- **FACT** `native/src/core/safetensors.cpp:153-160` `Safetensors::advise_dontneed(data, bytes)`: 對 mmap 區調 `MappedFile::advise_dontneed` → `::madvise(..., MADV_DONTNEED)` (os.cpp:250-261)。這是「邊讀邊丟」機制：讀過一段 tensor 就告訴 OS 該段 page cache 可丟棄，避免 26 GB checkpoint 讀完後塞爆 host RAM。另有 `MappedFile::advise_sequential` (os.cpp:244-248, MADV_SEQUENTIAL)。docs/tricks.md #77 佐證：Qwen3-VL reload 每 32 MiB chunk `MADV_DONTNEED` 防 host RAM 膨脹。
- **FACT** `native/src/core/safetensors.cpp:314-373` `read_into(...)` 系列：host→host 讀取全部用 `std::memcpy` 或逐元素 dtype 轉換寫入呼叫方給的 dst（f32→bf16/f16 轉換在 CPU 上做）。即 per-tensor 存取由呼叫方決定讀哪些、讀多少。
- **FACT** `native/src/core/safetensors.cpp:232-312` `SafetensorsStreamWriter`（量化輸出側）: 先寫 `.tmp.<pid>.<seq>`、4 MiB setvbuf、`write_dev` 用 `cudaMemcpyAsync(D2H)+sync_download` 經 staging 再 fwrite (safetensors.cpp:289-295)，`finish()` fsync + 原子 rename (`publish_atomic`, safetensors.cpp:211-228)。

### 1.2 H2D pipeline = pinned double-buffer + 多線程 split-memcpy
- **FACT** `native/src/core/pinned_uploader.cpp:13-45` `PinnedUploader::PinnedUploader`: 分配 **2 個 `Pinned` slot**（默認 64 MiB，pinned_uploader.h:20），每個配一個 `cudaEventDisableTiming` event (pinned_uploader.cpp:30)。開工前先查 `os::host_mem_available_bytes()`，`2*slot + 512 MiB headroom` 放不下就降級 unpinned (pinned_uploader.cpp:17-20)。
- **FACT** `native/src/core/pinned_uploader.cpp:49-68` `PinnedUploader::upload`: chunk 化（slot_bytes 為單位）的 **double-buffered 上傳**：若本 slot 上筆仍在飛 (`in_flight_[slot_]`) 先 `done_[slot_].sync()`，然後 `copy_fast` host→pinned、`cudaMemcpyAsync(HostToDevice, stream)`、record event、`slot_ ^= 1`。拷貝與 PCIe 流水重疊，PCIe 不饱和。
- **FACT** `native/src/core/pinned_uploader.cpp:79-120` `copy_fast`/`worker_loop`: ≥4 MiB 的 memcpy 切給默認 4 線程池並行搬（`k_parallel_min_bytes=4MiB`, pinned_uploader.h:22），小塊走單線程 `std::memcpy`。`<256 KiB` 的 upload 直接單發 `cudaMemcpyAsync` 繞過 pipeline (pinned_uploader.cpp:51-53)。
- **FACT** hugepage pinned 的實現在 `os::alloc_hugepage` (os.cpp:457-482)：Linux 多 map +2 MiB、兩端 `munmap` 修到 2 MiB 對齊、`madvise(MADV_HUGEPAGE)` (os.cpp:472-479)；Windows 用 over-size `VirtualAlloc` + 指針前槽記 raw base (os.cpp:461-467)。`Pinned` 類（pinned.h/cuda_raii.h 一側）據 docs/tricks.md #1 在此 hugepage 區上再 `cudaHostRegisterPortable` 固定（INFERENCE：本次未直接讀 Pinned ctor 源碼，見 §2 補查）。
- **FACT** 載入策略的「哪些 tensor 常駐、哪些只過 ring」不在 safetensors/pinned_uploader 層決定，而在 engine/linear 層（見 §4）。safetensors+pinned_uploader 只是提供 mmap-on-demand + pinned 流水兩塊原材料。

## 2) Buffer / VRAM 管理

### 2.1 Arena — 單次 cudaMalloc 的區間著色池
- **FACT** `native/src/core/arena.h:25-41` `Arena`: 單一 `base_`+`capacity_`，`resize/try_resize/release` 全對整個 buffer 做 `cudaMalloc/cudaFree` (arena.cpp:60-92)。`try_resize` 捕 `cudaErrorMemoryAllocation` 回 false（arena.cpp:75-80）→ 上層可據此降級。
- **FACT** `native/src/core/arena.cpp:21-52` `arena::pack_slots`: **区间着色打包器**。輸入 `Slot{bytes, first, last}`（first/last = 生命期涵蓋的 phase 編號，見 engine/stages.h），按 bytes 遞減排 (arena.cpp:29-31)，把時間上互重疊的 slot 排進同一線性位址空間互不重疊的位置 (arena.cpp:37-49)，回傳 `Placement{offsets, peak}`。peak = 全部 7 個 DiT phase 打包後的單一 `cudaMalloc` 大小（README:403「interval-colored single-allocation arena packs all 7 DiT phases into one cudaMalloc」對應此函數）。
- **FACT** Arena 生命期：engine 層在 phase 之間用 `pack_slots().peak` resize 一次；`release()` 整個 `cudaFree`（arena.cpp:88-92）。文字編碼器 encode 期間不得同時持有 DiT render arena（docs/text_encoder.md:51「its own Arena ... DiT's render arena must not be allocated during it」）。
- **INFERENCE** bump 分配器（下）給單 kernel 內 scratch，Arena 給跨 phase 張量；兩者互斥使用場景由呼叫方遵守，無運行時保護。

### 2.2 bump.h — 無釋放計量分配器
- **FACT** `native/src/core/bump.h:12-39` `Bump`: `alloc(count,align=256)` 指針遞增，溢出拋 exception (bump.h:27-29)；`measure()` (base=nullptr) 模式先跑一遍算出所需字節數再實際分配 (bump.h:16, 31)；`fork()/take_max()` (bump.h:34-37) 支援分支各自量測取最大。無 free：整个 buffer 由上层（Arena slot 或 Heap alloc）統一回收。

### 2.3 Ring — pinned host → device 的多 slot 流水環
- **FACT** `native/src/core/ring.cpp:84-173` `Ring`: 構造參數 `Pieces{slot_bytes, copies[]}`、`slots`（slot 數，常 2-3）、device 基址、compute stream (ring.cpp:84-85)。自建 non-blocking copy stream (ring.cpp:94)。每 piece 一對 `copied_/freed_` event (ring.cpp:95-98)。
  - `issue()` (ring.cpp:123-133): 預發 window=`slots` 個 piece 的 `cudaMemcpyAsync(host→device slot, copy_)`；發 piece i 前 `cudaStreamWaitEvent(copy_, freed_[i-slots])` 等 slot 複用安全 — **事件驅動的 double/triple-buffering**，非 busy-wait。
  - `acquire(piece)` (ring.cpp:147-156): compute stream `cudaStreamWaitEvent(compute_, copied_[piece])` 後回 slot 指針 — 計算流只在該 slot 的 H2D 完成後才讀。
  - `release(piece)` (ring.cpp:158-164): 強制順序釋放，record `freed_[piece]` 於 compute stream，随即 `issue()` 補發下一 piece。
  - `issue_nothrow/release_nothrow` (ring.cpp:135-145, 166-171): 靜默失敗變體，供降級路徑。
- **FACT** host 側 buffer = `Pinned` (`native/src/core/ring.cpp:26-82`): 基底永远是 `os::alloc_hugepage`（2 MiB 對齊，見 §1.2），`pin()` 前檢查 `host_mem_available_bytes()` 需 `span+headroom` 放得下 (ring.cpp:49-52) + `H3_HOST_PIN_LIMIT_MB` 環境變量上限 (ring.cpp:16-23)，才 `cudaHostRegisterPortable` (ring.cpp:58)；任一不過則保留 hugepage pageable（仍 2 MiB 對齊，帶頭room 供後續 `pin()` 升級）。`Ring::Pieces` 的 `Copy{host,offset,bytes}` 指針即指向這塊 pinned 區 (ring.cpp:129-130)。

### 2.4 Heap — CUDA Driver VMM（cuMemAddressReserve）可駐留/可卸 VRAM 堆
- **FACT** `native/src/core/heap.cu:29-71`: `dlopen("libcuda.so.1")` 手載 9 個 driver 符號 `cuMemCreate/Map/Release/SetAccess/Unmap/AddressFree/GetAllocationGranularity/AddressReserve` — VRAM 管理走 **CUDA Driver VMM API**，非 runtime cudaMalloc。
- **FACT** `Heap::ensure_reserved` (heap.cu:134-148): `cudaMemGetInfo` 取 total VRAM，預留 VA 區 `max(total, 48 GiB)` round 到 granularity — **地址預留不佔physical VRAM**。
- **FACT** `Heap::alloc` (heap.cu:207-226): bump 式 offset，跨過 `mapped_` 邊界時按需 `cuMemCreate+cuMemMap+cuMemSetAccess` 新 physical chunk (heap.cu:216-222, map_pages heap.cu:93-110)。
- **FACT** `Heap::alloc_unmapped` (heap.cu:228-249): 對「tail 區」只推進 `virtual_mapped_` 不 map physical pages，同時把该区鏡像到 host `Pinned`（`ensure_host`, heap.cu:158-184）——README:403 「loads/calibrates tail blocks into a single staging slot and drains straight to pinned host RAM」的底座（docs/tricks.md #6）。
- **FACT** `Heap::set_resident(keep_bytes, stream)` (heap.cu:296-375) 是 VRAM 回收/還原核心：
  - 收縮：若尚無 host snapshot，先 `cudaMemcpyAsync(D2H)` 把已映射內容存进 host Pinned (heap.cu:311-320)，再逐 chunk `cuMemUnmap+cuMemRelease` 尾部 (heap.cu:324-330) — **physical VRAM 真還給驅動**（README:403 「reclaims 12.69 GiB on POST /free」對應 park()）。
  - 擴張：重 `map_pages` 同 VA 地址 (heap.cu:338-342)，失敗有 rollback (heap.cu:343-352)，然後從 host snapshot `cudaMemcpyAsync(H2D)` 恢復 (heap.cu:354-359) — 對應「restores in 473 ms」。
  - `park()=set_resident(0)` / `restore()=set_resident(used_)` (heap.cu:377-379)。
  - host snapshot 尾段常駐 pinned：`pin_host_tail` 只 pin `[mapped_, used_)` 尚未回到 VRAM 的部分 (heap.cu:190-205, 332)。
- **FACT** OOM 處理：driver 呼叫回 `CUDA_ERROR_OUT_OF_MEMORY` → `oom_message(dev, ...)` 拋帶設備診斷的 exception (heap.cu:75-79)；`Arena::try_resize` 是 soft-fail 變體 (arena.cpp:70-86)。`tools/vram_balloon.cu` 存在（VRAM 壓力測試工具）。

## 3) 反量化路徑

### 3.1 載入期 dequant→requant（LoRA fold / 格式轉換）
- **FACT** `native/src/models/h3/dit_weights.cpp:55-70` `detail::load_linear`: stored==target 且無 fold-LoRA → 純 copy 上傳；否則 `linear::dequantize_weight(stored, in, l.values)` → `lora::fold` → `linear::quantize_weight(target, ...)`，values/stage/factors 全在 scratch Heap 上 (dit_weights.cpp:574-576)。即「反量化只在載入/校準期發生於 GPU scratch buffer，一次一層」。
- **FACT** `dit_weights.cpp:646` `load_refiner_pinned`（budget < 18 GiB 觸發，dit_weights.cpp:523）: refiner 全部以 **bf16 寫入 pinned host**（`try_pin`，dit_weights.cpp:85），GPU 只做 fold-LoRA 線的 D2H 出口 (dit_weights.cpp:124-125)。

### 3.2 INT4 (W4A8/W4A4) GEMM — kernel 內融合 dequant，無 staging buffer
- **FACT** `native/src/kernels/linear/int4_gemm.cu:42-` `gemm_kernel`: 權重以 **4-bit codes 直接從 global load**（`cp_async_cg_16` 搬 `q_w` 進 swizzled shared，int4_gemm.cu:108），`ldmatrix_x4` 讀出後 `mma.sync.aligned.m16n8k64.satfinite.s32.s4.s4.s32`（int4_common.cuh:206-227，原生 s4×s4 Tensor Core PTX，int8 指令的 k64 變體）做 INT4×INT4 整數累加，acc 為 int32；scale（activation `sA`、weight `sB`，`__half`，随 K-group 換 tile）在暫存器用 `fmaf(d, s0*sw0, acc)` 施加（int4_gemm.cu:200-213）。**無 dequant staging buffer**——codes 全程以 packed 形態流動。
- **FACT** `native/src/kernels/linear/w4a8_gemm.cu:107-122` W4A8 路徑：`run_mainloop` (int4_common.cuh:437-) 把 INT4 codes 在 shared 內 `unpack_store_16` 展開成 INT8（int4_common.cuh:393-398, 501-504），走 `mma_s8_m16n8k32`，per-group `rescale_ni2` 於組邊界重縮放 acc (int4_common.cuh:611-613)。同 kernel 融合 epilogue：DualSwiGLU gate 對偶 (int4_gemm.cu:182-185)、bias、rank-32 BF16 SVD LoRA 用 `cp.async` T/Lup tile + `mma_bf16_m16n8k16` 加回 (int4_gemm.cu:277-302; w4a8_gemm.cu:41-99)——**LoRA-up 也在 GEMM epilogue 內完成，無額外 VRAM pass**。
- **FACT** `native/src/kernels/linear/int4_swiglu.cu:224-234` `gemm_swiglu_quant128_kernel`: GEMM+SiLU+AND+INT4 requant 一 kernel 完成（next-layer activation 直接產 INT4 codes），省掉 BF16 中間張量與獨立 quant kernel。
- **FACT** NVFP4: `nvfp4_gemm_120a.cu:8-112` 用 CUTLASS CuTe `SM120::BLOCKSCALED` MMA atoms（`mma_nvfp4_m16n8k64` / `mma_mxfp8_m16n8k32`，sm_120 專屬）；`unpack_nvfp4_32_to_mxfp8` (nvfp4_gemm_120a.cu:157-181) 在 shared 內把 e2m1→e4m3（`cvt.rn.satfinite.e4m3x2.f16x2` PTX，nvfp4_gemm_120a.cu:143-146），仍為 kernel 內融合、雙 shared stage。檔案名 `120a` + `Path::w4a8` 驗證分派 (nvfp4_gemm_120a.cu:753-800)：NVFP4 走 w4a4 與 w4a8 兩條 activation path。
- **FACT** `native/src/kernels/linear/w4a4_c.cu:1-40` 裸 C ABI 外殼（`h3/w4a4_c.h`，`set_error` thread_local 字串），暴露 validate+launch 給宿主（ComfyUI 節點）——也是可移植性邊界點。
- **FACT** calibrate_int4.cu: 校準 = `build_smooth_kernel`（per-column RMS smoothing，calibrate_int4.cu:69-78）+ `gptq_group256_kernel`（Hessian-guided 誤差傳播，calibrate_int4.cu:296-）+ Walsh–Hadamard（convrot，calibrate_int4.cu:167, 207）；`CalibrateOptions`（calibrate_int4.h:22-46）含 `diag_gptq`、`hessians_dir`、`act_scales`、`fold_loras`，結果按 `compute_cache_key`（quantize.cpp:207-219）快取成 self-contained INT4 safetensors sidecar（`try_open_nvfp4_cache` 同型驗證 quantize.cpp:236-262）。
- **INFERENCE** W4A8 對「streaming resident 區」無差異：resident 與 streamed block 用同一 kernel 集合，差異只在 §4 的載入/駐留層。

### 3.3 格式目錄
- **FACT** `native/src/kernels/linear/linear.h:17-30` `Format = {int8, bf16, int4, nvfp4}`；`quantize_weight/dequantize_weight` 每格式重載 (linear.h:90-132)。INT4 codes 11.8 GB 主張對應 `weight_bytes(int4,...)`（rows*cols/2 + scales + rank-32 LoRA pairs）。

## 4) Streaming 機制本體

### 4.1 載入期：邊載入邊卸到 pinned host
- **FACT** `native/src/models/h3/dit_weights_internal.h:108-146` `load_dit_blocks`（template，INT8/BF16 路徑）：逐 block 計算 `aligned_bytes[i]`（header+4 linear，256 對齊→granularity 對齊，:117-123）→ `pick_resident_blocks` 決定 resident 數（:124）→ 對 `i >= resident` 的 block 設 `l.block_stage = stage_buf`（單 block 大小 scratch，:128, 134-136）。`Load::alloc`（dit_weights_internal.h:49-56）此時改走 `heap.alloc_unmapped` → 回傳 **pinned host 鏡像地址**，kernel/上傳寫進去等於直接寫 host RAM，VRAM physical pages 從不映射。
- **FACT** `dit_weights.cpp:276-287` `finish_block`：streamed block 寫完後 `cudaMemcpyAsync(D2H, heap→stage_buf)` + `rebase_block`（指針基址 stage_buf，:283）+ 每 block `os::trim_working_set()`（:286，EmptyWorkingSet/SetProcessWorkingSetSize 級別操作把已讀 mmap 頁從 working set 踢掉）。配合 §1 的 `advise_dontneed`：26 GB checkpoint 讀完 host 常駐 ≈ streamed 權重 pinned 區，其餘頁可丟。
- **FACT** `dit_weights.cpp:289-309` `pick_resident_blocks`：budget ≤ 18 GiB 時假設 activation arena 需 3277 MiB，否則 1536 MiB（:294-296）；能全 resident 就全 resident，否則前綴累加 block 直到 `acc + block[i] + max(arena, ring2slot) > budget` 停——**resident 是前綴 [0, resident)，streamed 是後綴**。
- **FACT** INT4 self-contained 快路徑同型：`load_quantized_blocks` 定義於 `models/h3/dit_quantize.cpp:887`，由 `stream_dit_blocks`（dit_weights.cpp:548-605）調用，回傳 resident 後以 `heap.host_at(block_offset[i])` 組 `stream_pieces.copies`（dit_weights.cpp:590-597）。

### 4.2 推理期：2-slot event-driven ring，逐 block lease
- **FACT** `native/src/models/h3/dit.cpp:378-395` `run_dit_blocks_eager`：`resident < block_count` 時構造 `Ring(model.stream_pieces, /*slots=*/2, b.stream_ring, stream)` 並 `ring->prefetch()`（= `issue()`，ring.h:110）預發 window 個 H2D。循環中 resident block 直接跑；streamed block `ring->lease(i-resident)` 取得 device slot → `rebase_block` 換指針 → `run_block` → guard 析構自動 `release`（ring.h:74-99, 112-114）並觸發下一 piece 預發。**雙缓冲 = 2 device slots + per-piece copied/freed events，H2D 與 compute 並行**（§2.3 機制）。
- **FACT** `dit.cpp:857-866` `run_refiner`：offloaded refiner 复用同一 `b.stream_ring` 當 bf16 載入 stage（norm+linear 分批 lease）。
- **FACT** `models/h3/dit_sampler.cpp:533-646` `allocate_dit_heap`：運行期重規劃。budget 算式（:570-579）：`hw_budget = free_vram + arena.capacity + heap.mapped`（本次可回收總量），`fixed_vram = 450 MiB ctx + branch_heap`，`cap = vram_budget - fixed_vram`（用戶 `--vram-budget` 減去常駐後才是可用），再減 `extra_vram`（CFG/DWD 額外 + :569 `dwd_capture_bytes`），`safety = 512 MiB`（:578）。 fits → `commit_resident(heap_used, ...)`（resident=全部）；否則反向掃 `for r = block_count-1..0` 找最大 `keep=w.block_offset[r]` 使 `keep + arena_peak + 512MiB ≤ budget`（:622-625），`set_resident(keep)` 把尾段 VRAM **cuMemUnmap 歸還**、`pin_host_tail` 把未歸部分鎖進 pinned（:596-601, 629），重建 streamed copies（:637-640）。residency/arena 尺寸變動時 `graph_cache->clear()`（:593-595）——streaming 與 CUDA graph capture 互斥於變動點。
- **FACT** `dit_sampler.cpp:131-134` `Slots::peak/place_into` = `arena::pack_slots`（§2.1）；`stream_ring` 本身也是 colored slot（:619 `slots.add(b.stream_ring, ring_bytes, setup, head)`），住 Arena。
- **INFERENCE** 「layer-by-layer streaming from SSD」的真實鏈路：SSD→(OS page cache, mmap+advise)→[載入期一次性]→pinned host mirror；每 denoise step 的 steady-state 是 pinned→2-slot device ring。SSD 只在冷載入/校準時被讀；稳態重複執行時 SSD 熱度取決於 OS 是否丟了 pinned 之外的鏡像頁（pinned 不可丟）。

### 4.3 hugepage 用途
- **FACT** host 側 hugepage（`os::alloc_hugepage`，2 MiB，§2.3）服務於 pinned staging 的 2 MiB 對齊，使 H2D 大拷貝走對齊路徑且可整區 `cudaHostRegister`；POSIX 路徑未用 `MAP_HUGETLB`（os.cpp mmap 呼叫無此 flag，§1.1），Linux hugetlbfs/THP 非硬依賴。

## 5) 中間張量生命周期（arena slots / denoise 期）

- **FACT** `models/h3/dit_sampler.cpp:515-565` `Slots` 登記表：每個中間張量註冊為 `Slot{ptr, bytes, first_phase, last_phase}`——階段的實例：`setup → inputs → attention_in → attend → attention_out → mlp → head`（如 `b.attn` 只活 `attend..attention_out`，:556；`b.y` `attention_out..mlp`，:557；`b.mlp_scratch` 只在 `mlp`，:559；`b.h` `inputs..head`，:549）。`plan::step_cache`（tea/taylor 跨 step 緩存 prev_denoised）是極少數跨 head 存活的 slot（:544-548）。
- **FACT** `dit_sampler.cpp:131-134` 全部 slot 經 `arena::pack_slots` 区间著色後塞進單一 Arena（§2.1）：同一 phase 內互重疊的張量佔不同偏移、不相重疊的複用同一偏移，`peak()` = 單一 `cudaMalloc` 上限。`measure_cfg_arena`（:286）先以 Bump::measure 同法算 CFG 雙分支峰值再 resize。
- **FACT** denoise 主循環 `evaluate → run_dit_blocks_eager`（dit.cpp:376-）每 block 讀寫 `b.h`（hidden rows×3072 bf16）、attn scratch、mlp scratch——這些都在著色區間內輪換，**每個 denoise step 無新的 cudaMalloc**；VRAM 變動僅發生在 `allocate_dit_heap` 的 residency 重規劃點（§4.2）與 graph_cache clear/re-capture。
- **FACT** `engine/engine.cpp:962` `out.peak_bytes = max(dit_peak, heap.mapped + branch_heap.mapped + arena.capacity)`——engine 上報的 peak 即三堆之和，對應 README 的 peak 數字。
- **INFERENCE** `stages.h`（engine 層）管的是 host 側編解碼流水線階段（Prompt/Sheet/Guide/Sound/Encoded/Decoded + Codecs 類），其 `encode_scratch_bytes/decode_scratch_bytes` 復用同一個 engine Arena 但與 DiT render arena 不同时持有（docs/text_encoder.md:51）。

## 6) MultiDiffusion windowing 實作

- **FACT** `engine/pack.cpp:623-663` `plan_windows`：`--window-frames/--window-overlap` 給定或自動（`estimate_single_pass_bytes > budget` 時 auto，win_t=42/27/22 latent tokens 按 budget ≥14/≥9 GiB 分檔，:639-643）；window 起點 `for s += stride_t` + 強制尾窗 `last_s = total - win_t`（:646-649），`overlap_t = win_t - stride_t`。engine.cpp:709-712 調用並在 `--cfg > 1.0` 時直接 throw（windowed 模式不支持 CFG）。
- **FACT** `engine/engine.cpp:618-667`：window 數組轉 `model::ContextWindow`（layout/cond/pin_video_t/pin_audio_t），`WindowBlend::{auto_,average,pin}`（options.h:23）；auto 且無 guide → pin。引擎以 `model::render_windowed`（engine.cpp:792）進入模型層。
- **FACT** `models/h3/dit_windowed.cpp` 兩條執行策略：
  - `render_blended_windows`（:525-643，真·MultiDiffusion）：每 step 内 `for windows` 逐窗 `evaluate`（每窗一次完整 DiT 前傳，:547-566 區域），结果按三角權重 `accum_video`（:41-51，`weights[j]` 乘加進全長 acc）累加＋`w_video[]` 計權重和，`normalize_and_step_windowed`（:509-520）歸一化後才做一次 Euler/piFlow step（`x += dt*((x-acc)/sigma)`）——**每 step N 次前傳、1 次步進**，窗間以 `overlap_rel_l1`（:63-）自相似度量做 pin/average 選擇（:561-563 附近）。
  - `render_sequential_windows`（:366-505，鏈式）：窗按序完整 denoise（每窗 `for step: evaluate+step`，:440-448），後窗用 `copy_video(... pin_video_t)` 把前窗已定段 pin 進 latent mask（:404-418, 170-174），全程僅一個 window-sized workspace。
- **FACT** workspace 常量化：windowed 模式 VRAM ∝ 單窗 rows（`win_v_floats`），全長 `acc_video/out_v` 在 host `std::vector<float>`（:368-372, 529），非 VRAM——這正是 budget 不夠單 pass 時的降級手段（engine.cpp:643 「single-pass needs ~X GiB > budget」提示）。
- **FACT** `render_windowed` 入口限制（:645-653）：不支持 CFG、不支持 `--dwd-adapter`。

## 7) pi-H3 DWD decoder-free 路徑

- **FACT** `native/src/models/h3/dwd_head.cpp:170-451` `SolH3DWDHead`：從 `--dwd-adapter` safetensors 載入 `dwd_pixel_refiner.blocks.*`（:250，層數自 checkpoint 推得 :434，README:444「8-block」），僅接受 ConvRot-256 int8_tensorwise（:158 校驗 `comfy_quant`）；`run_expand/run_blocks/run_decode`（:266, 294, 402）以 `nn::Tensor<bf16>` 小網路把 latent **直接展开成像素帧**（`ShiftSchedule::BlockStep::blocks_done` :37-42 逐步解凍像素塊），產 `result.dwd_frames`（dit.h:73 `std::vector<std::uint8_t> dwd_frames`，直接是 RGB 字节）。
- **FACT** DiT 側整合：adapter 含 DiT tensors 時作 `adapter_overlay` fold 進權重（engine.cpp:354-364 `has_dit_adapter_tensors`），否則純 head；`run_dwd_head`（dit_sampler.cpp:425-451）在 sampler 尾段執行，`dwd_cap_arena` 獨立小 Arena（:701 `dwd_capture_bytes`）並計入 budget（:576）。
- **FACT** VAE 跳過實錘：engine.cpp:806 + codecs.cpp:635-641 —— `result.dwd_frames` 非空時 `decode_outputs` 的 decode_scratch 降為音頻用 512 MiB（engine.cpp:804-808），codecs.decode 直接 `out.frames = result.dwd_frames`，日誌 "decode: dwd_head: SolH3DWDHead"——**2.4B Video VAE decoder 完全不起載入/不佔 VRAM**。windowed 模式不支持 DWD（dit_windowed.cpp:651）。
- **INFERENCE** DWD 是「低顯存」另一支柱：省掉的不只是 decode scratch，而是整個 Video VAE（fp 原精度 ~5 GB 級別）常驻權重。

## 8) CLI / Config 低顯存開關面

- **FACT** `native/src/engine/options.h:30-80` `Options`：`std::size_t vram_budget = 0`（0=auto 全卡）、`window_frames/window_overlap/window_blend/is_window_rope_global`、`dwd_adapter`、`is_preload_codecs`、`is_text_int4/is_vae_encode_int8/is_vae_decode_int4`、`act_scales/hessians/capture_hessians`、`gpu::Overrides overrides`、`plan::Settings attention`（spark/reuse/tea 等）。
- **FACT** `native/src/engine/options.cpp:287` `--vram-budget`（支援 `6gb` 字面量，parse 於此）；`:331` `--quant <part>=<type>`，parts=`dit|attn|attn-dense|attn-sparse|vae-video-enc|vae-video-dec|text`，dit 可選 `bf16 int8 w4a4 w4a8 nvfp4 nvfp4a8`（:161）——**六個子系統各自可降精度**是低顯存的另一半開關面；`:284` `--preload-codecs`；`:257-259` act-scales/hessians。env：`H3_HOST_PIN_LIMIT_MB`（ring.cpp:16）、`H3_HOST_RAM_MB`（docs/cli.md:347 測低 RAM 路徑）。
- **FACT** 無獨立 `--stream` 旗標：streaming 與 residency 全由 `vram_budget` + live `cudaMemGetInfo` 自動規劃（§4.2、docs/tricks.md #7）。
- **FACT** HTTP 面：`native/apps/h3/serve.cpp:273` `POST /free` → engine `free_vram`（engine.cpp:984-990：sync → `park_heaps`（:62-68，arena.release + heap/branch_heap.park）→ `e.codecs.reset()` 卸載 TE/VAE）。stats 上報 `resident_blocks/total_blocks`（engine.cpp:425, 949）與 `vram_budget`（engine.h:99）。
- **FACT** `engine.cpp:56-59` `effective_budget_bytes`：用戶 budget 減 450 MiB ctx overhead 後才是可分配上限（與 §4.2 的 `fixed_vram` 一致）。

## 9) Text Encoder + VAE 記憶體處理（6 GB 到底涵蓋什麼）

- **FACT** `docs/text_encoder.md:48-51`：Qwen3-VL 32B 25.6 GB 權重在 `open` 時一次 copy 進 2 MiB 對齊 pinned host 區，推理期 VRAM = ring 1.46 GB + prefix K/V 0.19 GB + activations ~0.5 GB ≈ **2.2 GB，只在 encode 期間存在**；「the DiT's render arena must not be allocated during it (engine sequencing, S2-01)」——TE 與 DiT render arena 時分復用，engine 層負責排序。
- **FACT** `engine/stages.h` `Codecs::encode_scratch_bytes/decode_scratch_bytes` + `engine.cpp:768-773`：非 windowed 且需 VAE decode 時，`prepare(..., stage_bytes=decode_scratch)` 把 decode 工作區計入 residency 規劃（會擠壓 resident 數）；`ensure_vram`（engine.cpp:70-100）在 encode/decode/DWD 前自動 `arena.release → branch_heap.park → heap.set_resident(keep)` 逐級讓位（docs/tricks.md #9）。
- **FACT** Video/Audio/Image VAE 與 `:ref` LoRA 全走 pinned + 2-slot Ring 常駐 0 VRAM（docs/tricks.md #69/#71/#74/#26：audio VAE「0 persistent VRAM」、Image VAE「0 persistent VRAM, Resident/Ring Auto-Plan」、`:ref` LoRA「0 MiB persistent VRAM」）。`CodecPaths`（stages.h:133-146）帶 `vram_budget`/`is_preload_codecs`/int4 VAE-dec 開關。
- **INFERENCE**（基於上列 FACT 合成）：**6 GB 是整條 pipeline 的預算而非 DiT 獨享**——DiT resident 權重+ring+arena 與 TE 2.2 GB、VAE scratch 靠「同時只有一方持有 VRAM」的 engine sequencing + heap park 復用同一預算；6 GB 配方下 VAE-decode 用 int8、DiT 尾塊全 streaming，峰值落在 arena+ring+resident 前綴（5.5 GiB，docs/cli.md:181）。
- **FACT** 大预算互動：≥18 GiB 且 ≥7.5 GiB free 時 TE 走 high-priority stream 與主串流 VAE 並行（docs/tricks.md #60）——低 budget 自動退回串行。

## 10) 可移植性評估素材（Metal backend 視角）

- **FACT** 公開 ABI 已是後端中立：`include/h3/engine.h` 僅 1 處提 `cuda_stream`（:105，`void*`）；`w4a4_c.h` 純 `extern "C"` + ABI version/last_error（:24-28）。CUDA 型別洩漏全在 native 層：**744 個 `cudaStream_t` 出現**橫掃 src/（grep 計數），`models/`、`engines/`、`core/arena|ring|heap` 都以 `cudaStream_t` 穿線——換 Metal 需要把 stream/event 抽象成 protocol 型別或 typedef 層。
- **FACT** 必須逐點重写的 CUDA-specific 面：
  1. **Driver VMM 三件套** `cuMemAddressReserve/cuMemCreate/cuMemMap(+SetAccess/Unmap)`（heap.cu:29-71, 134-148, 311-359）——Metal 無等價「同 VA unmap/remap physical」；`park/restore 零指針重建`語義要改成 MTLBuffer 生命期或 CPU 直寫 + residency 標記。
  2. **pinned/register**：`cudaHostRegisterPortable`（ring.cpp:58）→ Metal 用 shared storage 即可（反而更強，UMVM 免拷貝）；ring 的 H2D `cudaMemcpyAsync` 語義可退化成「CPU 寫進 MTLBuffer 內容」。
  3. **PTX 內嵌**：`mma.sync.*.s4/s8/bf16`（int4_common.cuh:206-260）、`cp.async.cg`、`ldmatrix.x4`、swizzle64/128 XOR 佈局（int4_common.cuh:272-276）、`cvt.rn.satfinite.e4m3x2.f16x2`（nvfp4_gemm_120a.cu:143-146）、CUTLASS CuTe `SM120::BLOCKSCALED`（nvfp4_gemm_120a.cu:8）——Metal 對應 `simdgroup_tensor_ops`/`mattrib_*`，但 **s4 MMA 在 sm_90+ 已被移除**（options.cpp:487 自述），tela 的 W4A8 靠 sm_89/sm_120 路徑；Metal tensor core 只有 bf16/fp16/fp8 → **INT4 GEMM 需完全重寫成 dequant-to-fp16 或 fp8 kernel，s4 原生指令無對應**。
  4. **CUDA Graphs**：`cuda_graph`×32 命中 + `graph_cache`（dit.h:190）+ residency 變動即 clear（§4.2）——Metal 用 MTLIndirectCommandBuffer/graph encode，邏輯等價可移植。
  5. `cudaMemGetInfo`（dit_weights.cpp:519, dit_sampler.cpp:574, engine.cpp:71）→ Metal `recommendMemoryAllocationSize`/counter sample。
  6. `dlopen("libcuda.so.1")`（heap.cu:51）為唯一動態載入點；cuBLASLt 經 `kernels/linear/blas.cpp`（35 處 cublas 引用）——換 MPS/Metal GEMM。
- **FACT** 架構分派：`__CUDA_ARCH__ >= 1200` 守衛 NVFP4 atoms（nvfp4_gemm_120a.cu:93-159），runtime 檢查 sm_120/121 否則 throw（nvfp4_quant.cu:1171, 1304）。
- **INFERENCE** 層抽象品質：**分層乾淨但 CUDA 穿線深**。core(文件/os) → core(arena/ring/heap, CUDA-heavy) → kernels(純函數式 launch API) → models(nn::Tensor 極薄) → engine(C 邊界中立) 的單向依賴成立；移植 Metal 的切割點= (a) stream/event 型別 typedef 化、(b) heap VMM 語義重發想、(c) kernels/ 目錄整體後端化（~6.6k 行 .cu PTX）、(d) graph cache 適配。models/engine 層邏輯（residency 算法、ring 事件序、著色打包、MultiDiffusion）基本後端中立、可原樣搬移——它們只調 `launch_gemm`/`Ring`/`Heap` 抽象。

## 11) README 主張 vs 代碼現實（6 GB claim）

- **FACT** 主張原文 `README.md:39`「6 GB to 96 GB VRAM scaling ... hugepage streaming down to 6 GB GPUs」、`:94`「Character Swap From 21 GB Down to 6 GB VRAM (Ref2VA)」、`:403`「fitting the 54B stack into 6 GB VRAM ... reclaims 12.69 GiB on POST /free」。配方原文 `docs/cli.md:181-185`：`tela render --vram-budget 6gb --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --lora none --lora ...:1.0:branch --ref sheet.png --ref guide.mp4 --audio forced`，註記「5.5 GiB net peak VRAM, +0.0% DiT overhead vs resident W4A8」。
- **FACT** 達成該模式的組件組合（全部在碼可對號）：(1) INT4 self-contained checkpoint + `--quant dit=w4a8`（§3）；(2) resident 前綴 + 後綴 streaming（`pick_resident_blocks`/`allocate_dit_heap`，§4；`--vram-budget 6gb` → cap = 6 GiB − 450 MiB，engine.cpp:56-59）；(3) token_refiner <18 GiB 自動 offload 到 pinned（dit_weights.cpp:523）並復用 idle stream_ring（dit.cpp:857-866）；(4) branch LoRA（`:branch`，VRAM 僅 factors，dit_weights.cpp:681-721）；(5) `--quant vae-video-dec=int8`（s4x4 kernel 在 sm_90+ 被移除，options.cpp:487 明言）；(6) TE/VAE/`:ref` 0 常駐 + sequencing/park（§9）。可選另一支柱：DWD 免 VAE（§7）與 windowing 壓 workspace（§6）。
- **FACT** 「6 GB」在碼中**無硬編碼常數**：它只是餵給通用 planner 的 budget 輸入（18 GiB/14 GiB/9 GiB 才是碼中的分檔閾值，dit_weights.cpp:294-296, 523; pack.cpp:641-643）。5.5 GiB net peak 是文檔測量值，對應 `out.peak_bytes` 上報式（engine.cpp:962）但本次純源碼無法復算。
- **INFERENCE** 機制鏈路 mmap→advise_dontneed→pinned mirror→2-slot ring→rebase_block 每環都有碼內函數且互相接線，無断點；「54B stack into 6 GB」成立的前提是 host RAM 裝得下 pinned 尾塊+refiner（~20 GB 級），README 未誤導但隱含此前提（docs/tricks.md #7、H3_HOST_RAM_MB 測低 RAM）。`26.9 GB/s`、`12.69 GiB`、`473 ms` 等具體數字来自 HF metrics JSON（README:54 指針），屬文檔宣稱，本次未獨立復測。

## 機器可檢索總表

| Subsystem | Files | Key functions | Mechanism one-liner |
|---|---|---|---|
| 權重讀取 | core/os.cpp, core/safetensors.{h,cpp} | MappedFile::MappedFile, Safetensors, TensorView, read_into, advise_dontneed | checkpoint read-only mmap 零拷貝 + MADV_DONTNEED 邊讀邊丟 |
| H2D 冷上傳 | core/pinned_uploader.{h,cpp}, core/os.cpp | PinnedUploader::upload, copy_fast, alloc_hugepage | 2×64 MiB pinned 雙缓冲 + 4 線程 split-memcpy  saturate PCIe |
| 上傳環 | core/ring.{h,cpp} | Ring::issue/acquire/release/lease, Pinned::pin | event 驅動的 N-slot pinned→VRAM 流水環（copy stream 分離） |
| 激活池 | core/arena.{h,cpp}, core/bump.h | arena::pack_slots, Arena::resize/try_resize, Bump::measure/fork | 區間著色把 7 phase 張量塞進單一 cudaMalloc；bump 計量分配 |
| 權重 VRAM 堆 | core/heap.cu | Heap::alloc/alloc_unmapped/set_resident/park/restore/pin_host_tail | Driver VMM 同 VA map/unmap；park=unmap+D2H snapshot，零指針重建 |
| Resident 規劃 | models/h3/dit_weights.cpp, dit_weights_internal.h, dit_sampler.cpp | pick_resident_blocks, load_dit_blocks, plan_dit_residency, allocate_dit_heap, commit_resident | budget=free−450MiB ctx−512MiB safety；前綴常駐後綴 streaming，运行期可重規劃 |
| Streaming 執行 | models/h3/dit.cpp | run_dit_blocks_eager, rebase_block, run_refiner | 逐 block lease 2-slot ring，指針 delta 重定基；refiner 復用 idle ring |
| 反量化/GEMM | kernels/linear/{int4_gemm.cu,int4_common.cuh,w4a8_gemm.cu,nvfp4_gemm_120a.cu,int4_swiglu.cu,w4a4_c.cu,calibrate_int4.cu,linear.h} | mma_s4_m16n8k64, run_mainloop, unpack_store_16, launch_gemm_120a, gemm_swiglu_quant128_kernel | 原生 s4/s8 MMA + fused scale/swiglu/requant/SVD epilogue，無 dequant staging |
| 校準/快取 | kernels/linear/calibrate_int4.{h,cu}, models/common/quantize.cpp, dit_quantize.cpp | Calibrator, compute_cache_key, try_open_nvfp4_cache, load_quantized_blocks | GPTQ+Hessian+convrot 校準寫 content-addressed INT4 sidecar，載入期免校準 |
| MultiDiffusion | engine/pack.cpp, engine/engine.cpp, models/h3/dit_windowed.cpp | plan_windows, render_windowed, render_blended_windows, render_sequential_windows, accum_video, normalize_and_step_windowed | budget 不足 auto 分窗；每 step N 次前傳加權累加一步進階，workspace 常數化 |
| DWD 免解碼 | models/h3/dwd_head.cpp, dit_sampler.cpp, engine/codecs.cpp | SolH3DWDHead::run_decode, run_dwd_head, dwd_capture_bytes | 8-block int8 head 直接 latent→像素，跳過 2.4B Video VAE（0 VAE VRAM） |
| Engine 編排 | engine/engine.cpp, engine/options.{h,cpp}, engine/stages.h, native/apps/h3/serve.cpp | effective_budget_bytes, park_heaps, ensure_vram, free_vram, Options(vram_budget/window-*/quant/dwd), POST /free | budget 減 ctx 後全局共享；encode/decode/DWD 前逐級 park；C ABI 後端中立 |
| TE/VAE 記憶體 | docs/text_encoder.md, docs/tricks.md #26/#69/#71/#74/#75/#77 | Codecs(encode/decode_scratch_bytes), Qwen3-VL ring, mmap embed gather | 0 常駐 pinned+ring 按需 2.2 GB，與 DiT arena 時分復用 |
