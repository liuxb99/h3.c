# H3cApp GGUF 原生推理源碼逐行分析（移植調研）

- 日期：2026-11-30（CST）
- 倉庫：https://github.com/antirez/h3.c（本地鏡像 `/Users/cyliu99/AI/h3c_mac_20261125/upstream_refs/H3cApp`）
- HEAD：`6529012a1c6992caf191c8150e315d5632563cc3`（"Site: screenshots and H3 Flash launch for v0.13.0", 2026-11-29 19:49 +0900）
- 授權：MIT (c) 2026 Salvatore Sanfilippo
- **僅讀分析**：本次唯讀源碼、未改任何既有檔案、未 build、未 commit，只新建本檔。
- ⚠️ 上游鏡像於 2026-11-30 06:59 被更新過（v0.13.0 重構，檔案 mtime 全部為當日 06:59:41）；本文所有行號均以 **06:59 checkout 後的 6529012** 為準並逐段重新核對，早前工作階段（舊 HEAD）的行號一律作廢。
- 標註約定：**FACT** = 直接引自源碼（行號可複核）；**INFERENCE** = 由源碼推出的判斷。
- 調研目的：移植「已成熟的 GGUF 原生推理源碼」，不是下載/執行模型。

## 檔案行數（FACT，`wc -l` @ 本 HEAD）

| 檔案 | 行數 |
|---|---|
| src/io/h3_gguf.c | 849 |
| src/io/h3_quant.h | 92 |
| src/io/h3_quant.c | 659 |
| src/io/h3_weights.c | 1126 |
| src/model/h3_adaln_curve.c | 780 |
| src/model/h3_adaln_curve.h | 45 |
| src/model/h3_dit_schedule.c | 909 |
| src/model/h3_dit.c | 1549 |
| src/gpu/h3_gpu.m | 14764 |
| src/gpu/h3_gpu_blocks.m | 985 |
| docs/GGUF.md | 1425 |
| docs/TECHNICAL.md | 811 |

（輔助檔：src/model/h3_hyperflow.c 272、h3_dit_block.c 1656、h3_dit_setup.c、h3_dit_weights.c 1514、h3_dit_comfy_block.c 987、src/core/h3_host.c 3571。）

---

## 功能區 1 — GGUF 容器層：`src/io/h3_gguf.c`（849 行）

### 1.1 Header / KV 解析（FACT）

`h3_gguf_read_header()`（def gguf.c:221，主體 244–398）：

```c
// gguf.c:244-250
    if (read_exact(f, magic, 4)) { ... return 0; }
    if (memcmp(magic, h3_gguf_magic, 4) != 0) { ... return 0; }
    uint32_t version;
    if (!h3_read_le(f, 4, &version) || version < H3_GGUF_MIN_VERSION) { ...
// gguf.c:330-357（tensor info 循環，節選）
        if (!h3_read_le(f, 64 + 8 + 8 + 4, &info->offset) || ...
            !h3_gguf_dict_add(store, info->name, (uint32_t)(info - store->infos))) ...
        uint64_t end = info->offset + padded_size;
        if (end > store->data_start) store->data_start = end;
        ...
        store->data_start = (store->data_start + H3_GGUF_ALIGNMENT - 1)
                            / H3_GGUF_ALIGNMENT * H3_GGUF_ALIGNMENT;
```

KV 掃描循環讀 key/type/length 後按 type 分派存值。**GGUF 的 tensor 原始字節從不被讀出改寫**——header 讀完後 `data_start`/`padded_size`（16 位元對齊）直接被存層引用。**dtype/quant type 不在 gguf.c 解碼**，僅記錄 ggml type id，交 `h3_quant_from_ggml()`（quant.c:87）映射。

### 1.2 `comfy.gguf.orig_shape` 還原（FACT）

gguf.c:158–166 註解（關鍵移植知識）：

```c
// gguf.c:158-166
/* ComfyUI loaders flatten n-d conv filters to 2D when exporting to GGUF,
 * and the gguf-py library refuses to restore the original shape when
 * reading the metadata back. ... A 3x3x1x1 conv3d filter read as plain
 * 2D still performs the 9 taps along its leading axis, but the spatial
 * layout and the broadcast semantics are wrong, ... garbage output. ...
 * It looks exactly like "the weights are fine but the output is noise",
 * which is the bug this table fixes. */
```

實作：`gguf_kv_orig_shape()`（def 158 前、key 常數 `comfy.gguf.orig_shape`）、`shape_value()`（170–197）、`apply_orig_shapes()`（199–219，在 header 解析末尾套用到 `store->info.dims`）。

### 1.3 名稱 notation 對映（FACT）

對映表不在 gguf.c，而在 `h3_weights.c` 的 `h3_weight_find` alias 表（weights.c:280–345）：

```c
// h3_weights.c:280-290（文本塔 LLaMA 系 -> 官方 HF 名）
    static const struct { const char *gguf, *official; } llama_layer_names[] = {
        {"input",          "embed_tokens"},
        {"attention.wq",   "self_attn.q_proj"},
        {"attention.wk",   "self_attn.k_proj"},
        {"attention.wv",   "self_attn.v_proj"},
        {"feed_forward.w3","mlp.up_proj"},
        {"output",         "lm_head"}, {NULL, NULL},
    };
// h3_weights.c:291-345（mmproj 視覺塔: norm1->ln1, ff_down->fc2 ... 完整表）
```

DiT 側 store 內建權重（.h3w）直接採官方 HF 命名，Comfy 命名由 import 端轉換（docs/GGUF.md，見 7.x）。另有 `comfy_quant_json()`（weights.c:361–395）讀 GGUF 的 `comfy_quant` 中繼資料 tensor。

### 1.4 dtype / quant type 處理與偵測

- `h3_gguf_inspect()`（gguf.c:522–596）：先分類 family（text_encoder / qwen / vae / dit，537–549），再偵測 AdaLN 形式與量化：

```c
// gguf.c:552-560（節選，dense vs curve vs HyperFlow 偵測）
    h3_gguf_free_info(info);
    info->dense_adaln = ...find("blocks.0.adaln_proj.linear.weight")...;
    info->curve_adaln = ...find("adaln_t_table")...;
    info->hyperflow = ... factored "blocks.N.adaln_proj.down" ...;
// gguf.c:568-583：GGUF ggml type -> info->quantized 顯示字串
```

- `h3_gguf_inspect_comfy_dit()`（452–521）：對 safetensors/目錄 store 偵測 `adaln_t_table`（490）與 HyperFlow factored `adaln_proj.down`（493–514）。
- GGUF 寫入側：`write_u32_le()`（602）等 + `h3_gguf_trim_text_encoder()`（def 626）——引擎會**重寫 GGUF 檔**把 64 層 Qwen 砍到 50 層（常數 `H3_QWEN_TRIM_MIN_LAYERS=50`、env `H3_QWEN_TRIM_CANDIDATE` 預設 false，h3_host.c:112–125；docs/GGUF.md:620–640）。

### 1.5 GGUF → 推理的資料路徑（回答 (a) 的第一半）

`h3_gguf_load_comfy_int8()`（gguf.c ~700–800，read_header 調用見 744）：把 Comfy 量化 GGUF 的 int8 tensor + `*_scale` tensor 原樣搬進 store，**int8 位元組不解量化**（INFERENCE：這是 import 層「搬移+附屬 scale」而非轉換；真正的引擎原生 Q2_K..Q6_K 路徑見功能區 3）。

---

## 功能區 2 — 量化格式與 bit-exact 參考：`src/io/h3_quant.{h,c}`

### 2.1 契約（FACT，h3_quant.h 全文要點）

```c
// h3_quant.h:4-12
/* Block-quantized weight formats from GGUF files (ggml's layouts) and
 * MLX's affine group quantization, with plain-C reference dequantizers.
 * The engine never computes on these formats directly: it expands a tensor
 * (or a streamed block) to BF16/F32 on the GPU and runs its usual kernels,
 * so these references are what the GPU kernels are tested against.
 * Every ggml type stores consecutive blocks of block_elements values along
 * a row; a row of n values (n a multiple of block_elements) takes
 * n / block_elements * block_bytes bytes. */
```

列舉的型別（17–32）：`NONE/F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K`。註解 34–35 明文：

```c
/* ggml's type id (GGUF tensor info) to h3_quant_type; H3_QUANT_NONE for
 * types the engine does not read (IQ*, TQ*, MXFP4, ...). */
```

**FACT：IQ1_S 等 IQ 家族這個引擎根本不解碼。**

Comfy int8 / ConvRot 契約（63–85）：int8×F32 scale（per-row 或 per-tensor）；ConvRot 時每 `group` 列先乘 Hadamard H_group（H4 的 Kronecker 冪、自逆矩陣），引擎**載入時一次性還原純權重**再跑慣用 kernel：

```c
// h3_quant.h:81-85
int h3_comfy_quant_parse(const char *json, uint32_t *group);
/* One row: the int8 values un-rotated (when group != 0), then times the
 * scale - in that order, so the multiply is the only rounding. */
int h3_comfy_int8_dequantize_row(const int8_t *source, float scale,
                                 uint32_t columns, uint32_t group, float *out);
```

MLX affine（55–61）：每列 uint32 小端打包 + 每 group BF16 scale/bias，`value = q*scale + bias`。

### 2.2 實作錨點（FACT，h3_quant.c）

`h3_quant_from_ggml()` 87｜`h3_quant_dequantize()` 349｜`h3_quant_dequantize_bf16()` 378（386：逐 block 走 F32 參考再轉 BF16，RNE）｜`h3_mlx_dequantize_row()` 397｜`h3_comfy_quant_parse()` 419｜`h3_convrot_rotate()` 443（H4 Kronecker 鏈、in-place）｜`h3_comfy_int8_dequantize_row()` 467｜float/half 轉換 `dequantize_float` 76–86、`h3_half_to_float/h3_float_to_half` 95–122。

這些純 C 參考與 Metal kernel（功能區 6）**bit-exact 對齊**（contract 明文「tested against」）——移植時 GPU kernel 的捨入次序必須照 copy：先還原 rotation、再乘 scale（單一捨入點）。

---

## 功能區 3 — 權重 store、QKV split 與載入分歧：`src/io/h3_weights.c`（1126 行）

### 3.1 Store 抽象

`h3_weight_store_open()`（def 68，目錄=多 shard safetensors）／`h3_weight_store_open_file()`（def 118，單檔 GGUF/h3w）。`h3_weight_find()`（477，帶 alias 表）、`h3_weight_dimensions()`（492）、`h3_weight_tensor_count()`（236）。

### 3.2 split-QKV 偵測完整布爾條件（回答 (b)；FACT）

```c
// h3_weights.c:155-199（全文）
/* Returns true if the store holds every Q, K and V matrix of the DiT,
 * in the official non-split layout, with the dimensions matching what
 * the forward pass expects. Such stores run the forward pass with the
 * head-major QKV layout instead, see h3_weights_qkv_split_supported(). */
static int h3_weight_qkv_split_candidate(const h3_weight_store *store) {
    if (!store) return 0;
    if (h3_weight_find(store, "adaln_t_table") >= 0) return 0;
    for (unsigned int block = 0; ; block++) {
        char prefix[64];
        if (!h3_block_prefix(prefix, sizeof(prefix), block)) break;
        const char *parts[3] = {"q", "k", "v"};
        for (int part = 0; part < 3; part++) {
            char name[96];
            if (!h3_weight_name(name, sizeof(name), prefix, parts[part], "weight")
                || h3_weight_find(store, name) < 0) return 0;
        }
        char qkn[96];
        if (h3_weight_name(qkn, sizeof(qkn), prefix, "q_norm", "weight") >= 0 ||
            h3_weight_name(qkn, sizeof(qkn), prefix, "k_norm", "weight") >= 0) {
            uint64_t shape[2];
            char qn[96];
            if (!h3_weight_name(qn, sizeof(qn), prefix, "q", "weight") ||
                !h3_weight_dimensions(store, qn, 2, shape) ||
                shape[0] % H3_QKV_HEAD_DIM || shape[1] % H3_QKV_HEAD_DIM) {
                return 0;
            }
        }
    }
    return 1;
}

static int h3_weight_qkv_split_supported(const h3_weight_store *store,
                                         int *gate_loras) {
    if (gate_loras) *gate_loras = 0;
    if (!store) return 0;
    int comfy_adaln = h3_weight_find(store, "adaln_single.weight") >= 0;
    int factored_adaln = h3_weight_find(store, "adaln_single.down") >= 0;
    if (!comfy_adaln && !factored_adaln) return 0;
    if (h3_weight_find(store, "adaln_t_table") >= 0) return 0;
    const h3_model_family_info *info = h3_model_family_inspect(store);
    if (!info || !info->dit || info->both_transformers) return 0;
    if (info->curve_adaln || info->dense_adaln) return 0;
    int gate_adaln = info->hyperflow &&
                     info->gate_type == H3_MODEL_FAMILY_GATE_DENSE;
    if (gate_adaln) {
        if (!h3_weight_qkv_split_candidate(store)) return 0;
        if (gate_loras) *gate_loras = 1;
    }
    return 1;
}

int h3_weight_qkv_split_info(const h3_weight_store *store, uint32_t *inner,
                             uint32_t *head_dim, int *gate_loras) {
    if (!store || !inner || !head_dim) return 0;
    if (h3_weight_find(store, "adaln_t_table") >= 0) return 0;
    if (!h3_weight_qkv_split_supported(store, gate_loras)) return 0;
    *inner = 3 * H3_HEADS * H3_QKV_HEAD_DIM;
    *head_dim = H3_QKV_HEAD_DIM;   // = 128（h3_weights.h:42）
    return 1;
}
```

調用端（載入迴圈內）：

```c
// h3_weights.c:973-979
            uint32_t qkv_inner = 0, qkv_head_dim = 0;
            if (qkv_split && name_tail(name, "attn.qkv", "weight")) {
                uint32_t expected = 3 * inner;
                if (columns == expected && expected % head_dim == 0) {
                    qkv_inner = inner; qkv_head_dim = head_dim;
                }
            }
```

**INFERENCE**：本 HEAD 全倉 `grep H3_QKV_LAYOUT` 命中 0（含 docs/）——我方假設的 `H3_QKV_LAYOUT` env 在 6529012 不存在；qkv_split 與否純由上述結構偵測決定（或由呼叫者決定是否讀 `_qkv` 變體名，見 3.4）。

### 3.3 重排公式的確切實作（回答 (c)；FACT）

載入 worker 只轉發引數（weights.c:727–732）：

```c
// h3_weights.c:727-732
static int h3_weight_load_worker(const h3_weight_load_request *request) {
    if (!h3_st_prepare_layer(request->store, request->request_name,
                             request->load_name, request->raw_i8)) return 0;
    return h3_weight_expand_tensor(request->store, request->load_name,
                                   request->tensor, request->raw_i8, 0, 0.0f,
                                   request->qkv_inner, request->qkv_head_dim);
}
```

`h3_weight_expand_tensor()`（weights.c:495–612）註解定義語義：

```c
// h3_weights.c:505-510
/* ...expanded to BF16 (or F32, for the int8 path) on the GPU at use
 * time... When qkv_inner and qkv_head_dim are non-zero the source tensor
 * is a fused attention projection in the official row layout [3*inner,
 * columns], and the destination instead holds head-major QKV rows: row
 * 3*block + part holds the part-th projection (q, k, v) of attention
 * head block, so the rows are gathered with a stride permutation. */
```

公式由 GPU kernel 落地——`h3_dequantize` kernel（h3_gpu.m:2003–2033），**一個 thread 負責一個量化 block，直接寫到重排後的目的地**：

```metal
// h3_gpu.m:2003-2033（節選）
kernel void h3_dequantize(device const uchar *src [[buffer(0)]],
    DT output_bf [[buffer(1)]], DF output_f32 [[buffer(2)]],
    constant DeqArgs &args [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const uint b = gid;
    const size_t src_row = b / args.blocks_per_row;
    const uint block = b % args.blocks_per_row;
    size_t dest_row = b;
    if (args.qkv_inner != 0u) {
        const uint heads_per_part = args.qkv_inner / args.qkv_head_dim;
        const uint source_head = block / args.blocks_per_head;
        dest_row = (size_t)(3u * src_row + (block % heads_per_part)) *
                   heads_per_part + source_head;
    }
    device const uchar *in = src + (size_t)b * args.block_bytes;
```

展開 `dest_row = 3·(src_row·heads_per_part + source_head)·head_dim + (block % heads_per_part)·head_dim + block_in_head`，即 **dst = head·3·head_dim + part·head_dim + d**（head-major 目的行序）。`blocks_per_head = head_dim / block_elements = 128/block_elements`（weights.c:520–521 送出）。wrapper 端驗證（h3_gpu_blocks.m:250–255）：

```objc
// h3_gpu_blocks.m:250-255（h3_gpu_dequantize, def 240）
    if (qkv_inner && (!columns || !qkv_head_dim || qkv_inner % qkv_head_dim ||
                      columns % block_elements ||
                      values != (size_t)3 * qkv_inner * columns)) {
        h3_gpu_set_error(gpu, @"invalid QKV row reorder"); return 0;
    }
```

**關鍵移植事實：重排不是「解量化後在 CPU 重排」，也不是獨立的 gather pass——它融進解量化 kernel 的寫入地址計算，一次完成；量化 block 位元組按 src block→dest block 一一搬移後原地解量化（同 block 數、同 block 大小）。** `qkv_inner=0` 時同一 kernel 退化為純 dequant（行序不變）。

comfy int8 版同型：`h3_gpu_comfy_int8_expand` kernel（h3_gpu.m:3817 `int8_f32 kernel:` 標記處）以 thread=row 做 `source_head/head_part/head` 的列層級 gather（weights.c:592–598 註解：「head boundaries land on whole 128-value groups, which is a row reorder of the int8 matrix」）。

### 3.4 載入期路徑分歧（resident int8 vs dequant BF16 vs raw blocks）

`h3_weight_load()`（weights.c:856–946）：

```c
// h3_weights.c:900-921（節選，int8 tensorless 轉換 + resident int8）
    } else if (!loaded) {
        if (!h3_st_prepare_layer(store, name, name, raw_i8)) goto done;
        uint32_t convrot_group = 0;
        const h3_weight_info *info = h3_weight_find_info(store, name);
        ...h3_comfy_quant_parse(... &convrot_group)...
        if (raw_i8 || store->resident_stream) {
            // 保留 int8：讀 int8 + scale，int8 矩陣必要時按列做 Hadamard 反旋轉
            if (!h3_weight_comfy_int8_layout(store, name, info, convrot_group,
                                             &group) ||
                !h3_weight_comfy_int8_scales(store, name, info, scales)) ...
            ... h3_gpu_comfy_int8_expand(gpu, tensor, raw, scales_tensor,
                    rows, columns, group, 0, 0) 或直存 int8 tensor ...
        } else if (quantized) { ... }
```

- **引擎原生量化（GGUF Q2_K..Q6_K/F16..）**：weights.c:922–927 `else if (quantized)` → 張量**以原始量化 block 形式常駐/留在磁碟**（h3_weight_dequantize_f32 1010–1056 提供 CPU 參考路徑），使用時 GPU `h3_dequantize` 展開。contract 明文（h3_gpu.h:196–197）：「The engine never computes on them directly: it expands weights to BF16 on the fly and only computes on BF16 and F32」。
- **resident_stream**（Comfy 量化 DiT 總開關）在 `h3_dit_weights.c` 決定（1190–1265 一帶：`resident_stream`/`comfy_direct` 判定，訊息 "resident in int8"，docs/TECHNICAL.md:410–414）；`store->resident_stream=1` 時 int8+scale 常駐記憶體，SSD 逐 block 串流（見 3.5）。
- **dequant 分歧點（回答 (a) 的第二半）**：weights.c:600–605（generic）→ `h3_gpu_dequantize()`：權重**載入時不落 BF16**、**使用時**（load worker / stream 每個 block）展開成 BF16 給 matmul；`raw_i8`/resident 分支（564–566、900–921）則以 int8 常駐、每層 forward 前展開一次。
- **Comfy int8 的 QKV 重排僅在非串流載入時套 kernel 版**：`h3_weight_load_worker` 與 896 行把 `req->qkv_inner` 傳 0；stream 路徑把 qkv args 塞進 GPU 串流載入（h3_gpu.m:935–941）。

### 3.5 Comfy int8 偵測與 SSD 串流協定（FACT）

```c
// h3_weights.c:771-776
int h3_weight_is_comfy_int8(const h3_weight_store *store, const char *name) {
    const h3_weight_info *info = h3_weight_find_info(store, name);
    if (!info || info->dtype != H3_STORE_I8) return 0;
    char scale_name[160];
    if (!comfy_companion(name, scale_name, sizeof(scale_name), ".scale")) return 0;
    return h3_weight_find(store, scale_name) >= 0;
}
// h3_weights.c:781-803（comfy_int8_layout）：dtype I8 + scale 為 store F32 矩陣
// (rows>=1 且 (columns==1 或 columns==rows)) -> 決定 per-tensor/per-row；
// json_group>0 時必須 columns % group == 0。
```

串流協定（weights.c:947–963 註解）：「streaming path loads the quantized weights of a layer on demand... never dequantizing the whole model... A row of the int8 matrix is `columns` bytes followed by 4 bytes per row of scale. The scales tensor, in store format, carries it as an F32 tensor」：

```c
// h3_weights.c:966-1009（prepare_stream_layer 節選）
static int h3_weight_prepare_stream_layer(..., char *int8_name, size_t int8_size,
                                          char *scale_name, size_t scale_size) {
    if (!h3_weight_is_comfy_int8(store, int8_name)) { ...plain safetensors fallback... }
    if (!comfy_companion(int8_name, scale_name, scale_size, ".scale")) return 0;
    if (h3_weight_find(store, scale_name) < 0) { ...error... }
    return 1;   // 傳给 GPU 的是 int8+scale 兩個 store tensor，kernel 端融合展開
}
// h3_weights.c:1056-1126（h3_weight_comfy_int8_scales）：讀 *.scale（store F32）
// 的 .json 屬性 {format: "int8_tensorwise"|rowwise, convrot, convrot_groupsize}，
// 轉成引擎 F32 格式：tensorwise 展成每列同一 scale；convrot 時 scale 本身也做 Hadamard。
```

---

## 功能區 4 — AdaLN curve：`src/model/h3_adaln_curve.{c,h}` + `h3_dit_schedule.c`

### 4.1 `adaln_t_table` contract（FACT，h3_adaln_curve.h:3–10 全文）

> 非 HyperFlow 的 H3cApp checkpoint 存 **PCA 壓縮的正弦 timestep 條件**：每步 AdaLN modulation row = `embed(t) @ weight.T + bias`，而 `weight = table @ basis.T`，`table` 即 **`adaln_t_table`：對 4097 個 1000 均分格點採樣过的正弦 matrix `S` 做 PCA 後的 `S*V`，[4097, 32]**；`adaln_curve_metadata` 為 int32 [3] = {grid, rank, max_grid_points}。

curve 端實作（h3_adaln_curve.c:5–13 註解）：k=32，grid 4097，eigen 分解 `S^T S` 取 top-32 特徵向量 `curve->basis`（`eigenvalues_topk` 44–87，Jacobi）。

### 4.2 載入與還原鏈（FACT）

```c
// h3_adaln_curve.c:118-126（h3_adaln_curve_from_store, def 88）
    const int metadata_ok =
        load_i32(store, "adaln_curve_metadata", 3, metadata, NULL, NULL) &&
        metadata[0] >= 1 && metadata[1] >= 1 &&
        metadata[2] == H3_ADALN_CURVE_MAX_GRID_POINTS &&
        (uint32_t)metadata[0] == grid && (uint32_t)metadata[1] == rank;
    const int table_ok = metadata_ok && load_f32(
        store, "adaln_t_table", (size_t)grid * rank, table, NULL, NULL);
```

`load_f32`/`load_i32`（267–283）優先 `h3_weight_get_tensor`（.h3w store），fallback `h3_safetensors_get_tensor_f32` —— **curve 直接從 GGUF import 後的 store 讀，不解包 GGUF**。`curve_basis()`（328–396）把 table×basis 還原回每 projection 權重並 cast BF16；`h3_adaln_curve_weight/bias()`（def 286/312 附近）供 `h3_dit_schedule_adaln_curve_projection()`（schedule.c:400–430）：

```c
// h3_dit_schedule.c:409-424（節選）
    if (!h3_adaln_curve_weight(curve, prefix, gpu, &weight, ...) ||
        !h3_adaln_curve_bias(curve, prefix, gpu, &bias, ...)) goto failed;
    float *coordinate = coordinates + (size_t)row * h3_adaln_curve_rank(curve);
    if (!h3_gpu_upload_bf16_rows(gpu, coordinate_tensor, coordinate,
                                  h3_adaln_curve_rank(curve), row, row + 1)) goto failed;
    if (!h3_gpu_matmul_bf16(gpu, activation, coordinate_tensor, weight, 1, bias,
                            1.0f, 0, 1) || ...
```

正弦 timestep：`h3_adaln_curve_embed_time_f32`（adaln_curve.c:221–236）與 `h3_dit_embed_time_f32`（schedule.c:81–124，freqs 11×2）同式。**格點線性插值**：`h3_adaln_curve_lerp`（237–250）+ `h3_adaln_curve_coordinates`（251–258）在兩相鄰格點間對 table row 做 lerp——curve 是格點表，任意 t 走插值。

LoRA 疊加：`h3_adaln_curve_patch()`（header:43；schedule.c `patch_loras` 348–373）在 schedule 构建時把 LoRA delta 疊到還原權重上（curve.c:143–147 記 patch 狀態）。

### 4.3 dense vs curve AdaLN 偵測（回答 (d)；FACT）

1. **import/inspect 層**：`curve_adaln` ⇔ 存在 `adaln_t_table`；`dense_adaln` ⇔ 存在 `blocks.0.adaln_proj.linear.weight`（GGUF：h3_gguf_inspect，gguf.c:552–556；safetensors：inspect_comfy_dit 490）。
2. **引擎選路階梯**（h3_dit_setup.c ~1655–1690）：

```c
// h3_dit_setup.c:1666-1684（節選）
        if (dit->hyperflow) {
            dit->schedule = h3_dit_schedule_precompute_two_time(...);
        } else if (curve) {
            fprintf(stderr, "h3: AdaLN from curve %s (rank %u, grid %u)\n", ...);
            dit->schedule = h3_dit_schedule_precompute_curve(
                dit->loras, dit->overlay, curve, dit->gpu, sigmas, ...);
        } else {
            dit->schedule = h3_dit_schedule_precompute(
                dit->weights, dit->gpu, sigmas, ...);   // dense adaln_single
        }
```

`curve` 需 `h3_adaln_curve_from_store()` 成功（setup.c ~1617–1628）且 gate 通過（1635–1641「gate dense weights against the compact schedule」）；HyperFlow 優先於 curve。快取：`h3_dit_schedule_import/export`（schedule.c:734/691，`h3_adaln_schedule.h3w`，cache hit 訊息見上方代碼）。**INFERENCE**：qkv_split 偵測把 `curve_adaln||dense_adaln` 一票否決（weights.c:179），即只有「舊式 adaln_single 矩陣」checkpoint 才走 head-major QKV 路徑。

---

## 功能區 5 — Schedule / sampler 語義：`h3_dit_schedule.c`、`h3_hyperflow.*`、`h3_dit.c`

### 5.1 FlowMatch Euler 等價（FACT）

```c
// h3_dit_schedule.c:33-39
/* The distilled checkpoints train with the official H3cApp
 * FlowMatchEulerDiscreteScheduler, whose step, for the unit shift it
 * uses, reduces exactly to the plain Euler step the engine takes:
 * the sigma the table is indexed by is sigma = 1 - t, so the engine's
 * step takes the model output at t, scales it by sigma_next - sigma =
 * t - t_next and adds it to x_t. */
```

timestep→sigma 映射即 **`sigma = 1 − t` 的反向軸**：`sigmas_from_adaln_table()`（schedule.c ~573–591）「`sigma[i+1] = 1 - table[i]`，末點 0」；distill 表同式 `sigma = 1 − i/(N−1)`（本 HEAD 於 src/*.c 內搜 `'1.15'`/`'distill'`/`'1218'` 全為 0 命中——**INFERENCE：1.15 shift、1218 lin-concordance、"11"/"22" 等訓練期採樣器只存在於 import 工具/上游訓練端，推理引擎不需實作**；`h3_dit_two_time_logit_normal` 在 h3_dit_schedule.h:79 有宣告，src/*.c 無定義/調用）。

### 5.2 HyperFlow schedule（FACT，h3_host.c）

```c
// h3_host.c:225-256（節選）
/* The base grids of HyperFlow H3 Flash's schedule.py (Apache-2.0). */
static const float hyperflow_grid4[] = {1.0f, 0.681872f, 0.205019f, 0.036496f, 0.0f};
static const float hyperflow_grid6[] = {1.0f, 0.825217f, 0.471725f, ..., 0.015517f, 0.0f};
static const float hyperflow_grid8[] = {1.0f, 0.931506f, 0.839236f, 0.703462f, 0.5f, ...};

int h3_hyperflow_schedule_build(int steps, h3_sigma_schedule *schedule) {
    const float *grid = steps == 4 ? hyperflow_grid4 : steps == 6 ? ... : NULL;
    const float video_shift = (float)H3_VIDEO_SIGMA_SHIFT;
    const float audio_shift = (float)H3_AUDIO_SIGMA_SHIFT;
    for (int index = 0; index <= steps; index++) {
        float base = grid[index];
        schedule->video[index] = video_shift * base /
            (1.0f + (video_shift - 1.0f) * base);   // shift 變換
        schedule->audio[index] = audio_shift * base / ...;
    }
    return 1;
}
```

另有 pi-H3 FlowEulerODEScheduler（max_raw_t 0.93/0.96 + shift 12/3，h3_host.h:135–139）與 renoise kernel（h3_gpu.m:1812–1824，`renoise_seed` 驅動）。**INFERENCE：sampler 語義完全沿用上游（校準表+shift 變換原封搬入），但「上游 train 期 logit-normal 採樣」在引擎侧只剩 import 契約。**

### 5.3 prediction 消耗 / Euler 更新 / clean 公式（FACT）

CPU 去噪（h3_dit.c:1043–1046 一帶 + :57 註解）：

```c
// h3_dit.c:57（註解，語義宣告）
 * clean = sample + sigma * velocity
// h3_dit.c:1043-1045（RES solver 分支；標準分支同式，delta = sigma[k]-sigma[k+1]）
        h3_res_step(clean + i*CH, x + i*CH,
            (x[i*CH+c] + sigma_from_timestep(dit->sigmas.video[step]) * velocity[i*CH+c]), delta, state)
// h3_host.c:2405-2409（VAE 端 clean 重組）
            clean[i*CH+c] = sample[...] + sigma_from_timestep(tail?0:sigmas.video[step])*velocity[...]
```

GPU Euler（kernel h3_gpu.m:1798–1810）：

```metal
// sample[i] += delta * velocity[i];  （wrapper h3_gpu_blocks.m:1967-2001）
    const float delta = dit->sigmas.video[step] - dit->sigmas.video[step + 1];
```

**符號判讀（INFERENCE，重要）**：引擎定義 `velocity = x0 − ε`（因 `clean = x + σ·v`），與 ComfyUI 的 velocity（`ε − x0`，`x0 = x − σ·v`）差一個負號；Euler 步因此寫成 `x += (σ_k − σ_{k+1})·v_engine`（σ 隨步遞減），與 ComfyUI `x += Δσ·v_comfy` 等值。移植時若拿 ComfyUI 權重/訓練慣用符號，**不可再自行加負號**。

HyperFlow：`h3_hyperflow_inspect()`（hyperflow.c:143–272：驗 `endpoint_time_embedder.proj_in.weight` 152–168、factored linear rank 檢查 116/232）只在 import 端驗收；運行期 factored LoRA 式線性（`y = up(down(x))`，h3_dit_private.h:60）在 block forward 內套用（h3_dit_block.c:133–141、206–214、363–378、495–535），**不移值合併進權重**（FACT）。two-time AdaLN：第二時間軸 `t2 = t/2 + 0.5`（h3_dit_schedule.c:154–156 等），`precompute_two_time`（setup.c 調用見 4.3 節選）。

---

## 功能區 6 — Metal GPU 層：`src/gpu/h3_gpu.m`（14764）+ `h3_gpu_blocks.m`（985）

### 6.1 JIT 單一大源碼串

全部 kernel 編譯成一個 `MTLCompileOptions` fastMath 源碼串；`h3_gpu_stream_block_weights()`（def 763）等 entry 透過 `h3_gpu_source_lock/ensure_source` JIT。kernel 名單（源碼內標記行）：dequantize 2003、euler 1798、renoise 1812、comfy int8→F32 3817、hadamard（h3_gpu_blocks.m:279–292 wrapper）。

### 6.2 串流逐 block 解量化流程（FACT）

`h3_gpu_stream_block_weights()`（h3_gpu.m:763–~943）：`block_index = gid/32`，每 thread 搬一個 32 位元組 block（bf16x2 SIMD，16 值/thread），`h3_gpu_source_read_bytes` 從磁碟 FD 讀對齊區段（源碼內 ~905–913），落地後若該層是 comfy int8，立即在 GPU 上融為 BF16（:930–941）：

```objc
// h3_gpu.m:930-941（節選）
            // Turn the loaded int8 weights into BF16 on the GPU: the scales are
            // already resident in memory and this runs once per streamed block.
            if (!h3_gpu_comfy_int8_expand(gpu, &gpu->block_tensor[...],
                    &gpu->stream_weight[...], &gpu->stream_scale[...],
                    (uint32_t)rows, (uint32_t)columns, group,
                    (uint32_t)qkv_inner, (uint32_t)head_dim)) { ...
                entry->qkv_inner = 0; entry->head_dim = 0;   // 降級：不再重排
```

resident int8 表示的建立（答 (a) 細節）：weights.c:900–921 讀 int8 列 + `.scale`，必要時列級 Hadamard 反旋轉（`h3_convrot_rotate` 443 CPU 版 / 啟動後 `h3_gpu_hadamard_rows_bf16` 做 activation 旋轉，h3_gpu_blocks.m:279–292）；`h3_dit_weights.c:1039/1200–1203/1260–1265` 為「resident in int8」判定與訊息；DiT forward 每層 QKV 直接 int8→BF16 展開（h3_dit_block.c:522–535：「Comfy int8: the QKV tensors are stored resident in int8」+ `h3_gpu_comfy_int8_expand(hidden_int8, scales)` + hidden 端 Hadamard 旋轉）。SSD 串流的逐 block 版在 `h3_dit_comfy_block.c`（987 行，`h3_weight_prepare_stream_layer` 供 int8+scale 名）與上面 763–943。

### 6.3 bit-exact 鏡像

`h3_dequantize` 的 per-type 參考段（h3_gpu.m:2033–2196 一帶，如 Q4_0:2035–2050 `d=as_type<float>(sv[64..67])`、nib RNE）與 h3_quant.c 純 C 參考一一對應（quant.h:6–8 contract）；輸出 BF16 或 F32（`out_f32` flag）供 matmul/attention 直用。**INFERENCE**：matmul/attention 不感知 QKV 重排——重排只發生在寫入端行序，attention kernel 依 head-major 假設切片，兩端契約就是 3.3 的 dest_row 公式。

---

## 功能區 7 — 五個必答問題彙總

| 問題 | 答案（錨點） |
|---|---|
| (a) 直接推理 or 載入轉換？ | **直接推理（量化 block 原位常駐/留盤）+ 使用時 GPU 展開**。宣告：quant.h:6–8、h3_gpu.h:196–197；分歧實作：weights.c:894–896（resident int8）/900–921（int8+scale 常駐）/922–927+600–605（量化 block→使用點 `h3_dequantize`/`comfy_int8_expand` 展開 BF16）。唯一「轉換」是 comfy 量化 GGUF 的 import：`h3_gguf_load_comfy_int8`（gguf.c ~700–800）與 `h3_weight_comfy_int8_scales`（weights.c:1056–1126）把 GGUF 的 int8+scale+comfy_quant JSON 原樣搬入 store 方言（int8 位元組不動）。 |
| (b) qkv_split 布爾條件 | weights.c:155–199 全文（見 3.2）：無 `adaln_t_table` ∧（每塊 q/k/v 皆在且 q_norm/k_norm 時 head_dim 整除）∧（adaln_single.weight 或 adaln_single.down 存在）∧ family.dit ∧ ¬both_transformers ∧ ¬curve_adaln ∧ ¬dense_adaln；hyperflow+dense-gate 時另需 candidate 全過並 gate LoRA。 |
| (c) 重排套在量化打包上的方式 | **不是解量化後重排，是打包位元組的 block 粒度 gather + 就地解量化**（h3_gpu.m:2014–2027 dest_row 公式；comfy 路徑為 row 粒度，128 值對齊整組）。iq1_s：本引擎 GGUF 路徑根本不支援 IQ*（quant.h:34–35）故不適用；若移植要支援，iq1_s 每個 32B block 含 256 值，128 值 head 切片會落在 block 中間，**行粒度/ head 粒度搬不移**，只能解量化兩次或改用 256 值粒度（INFERENCE）。Q2_K（64 值/block）可 4 值粒度、128 對齊整除可行。 |
| (d) dense vs curve AdaLN 偵測 | import 端：`adaln_t_table`→curve、`blocks.0.adaln_proj.linear.weight`→dense（gguf.c:552–556）；引擎端：hyperflow → curve（from_store 成功+gate）→ dense 三階梯（setup.c:1666–1684），schedule import 快取優先。 |
| (e) scheduler 是否沿用上游語義 | 核心 Euler 等價原封（schedule.c:33–39）；HyperFlow 校準 grid + shift 變換原搬（host.c:225–256）；sigma=1−t 反軸（schedule.c:573–591）；renoise/pi-H3 排程有註明出處。訓練期 1.15/1218/11/22 變體不在推理 src（grep 0）→ 僅 import 契約。結論：**沿用，且刻意只保留推理需要子集（INFERENCE 判斷）**。 |

## 8. 移植要點與我方 h3.c 的意外發現

1. **QKV 重排移植 = 一段 kernel 地址算式 + 兩個 wrapper 驗證**，不是 CPU 循環：公式 `dest_row=(3·src_row+part)·heads_per_head...`（h3_gpu.m:2014–2021），引數鏈 `weights.c:727-732/973-979 → h3_gpu_dequantize(h3_gpu_blocks.m:240) → args{columns,qkv_inner,qkv_head_dim}`；head_dim 常數 128（h3_weights.h:42）。
2. **`H3_QKV_LAYOUT` env 在本 HEAD 不存在**（grep 0，含 docs）——我方若有該 env 是我方 fork 自創，非上游。
3. 重排**僅**發生在 dense GGUF（adaln_single 舊式 checkpoint）的 dequant 寫入端；comfy resident 路徑同 kernel 另一入口、串流路徑在 h3_gpu.m:935 才帶 qkv args 且失敗即靜默降級（`entry->qkv_inner=0`）——移植要把降級路徑做成顯式錯誤，否則「輸出正常但沒加速」難查。
4. 符號：`clean = x + σ·v`（v=x0−ε）與 ComfyUI 慣例差負號（5.3），sigma=1−t 反軸——雙負號陷阱。
5. IQ/TQ/MXFP4 全家族不解碼：上游刻意把量化支援收斂在 F32/F16/BF16 + Q2_K..Q6_K + MLX affine + comfy int8；移植時別假設 iq1_s 可行。
6. ConvRot 語義：rotation 在權重側**載入時一次還原**（quant.h:70–72），activation 側每次 forward Hadamard（h3_gpu_blocks.m:279）；scale 本身也要同旋轉（weights.c:1056 起），捨入次序「先反旋轉、再乘 scale」是 bit-exact 關鍵。
7. AdaLN curve 是 PCA（S*V, 4097×32）+ 格點插值 + 每步 schedule 構建期 GPU 重建權重（eigen 特徵基在 import 端算好存 basis tensor）+ LoRA delta 疊加——不是運行期正弦。
8. 引擎會**重寫 GGUF**（trim 64→50 層 Qwen，預設關閉）與自存 `h3_adaln_schedule.h3w` 快取——移植要一併帶上，否則首 run 記憶體/時間特徵不同。
9. HyperFlow factored 線性（LoRA 式 up/down）運行期套用、驗收在 inspect（hyperflow.c:116/143/152–168）；我方若假設 import 即合併，會與上游行為分歧。
10. 上游 repo 於本日 06:59 更新至 v0.13.0（HEAD 6529012，重構把 sampler 移到 core/h3_host.c、schedule.c 只剩 precompute/precompute_curve/precompute_two_time/import/export）——我方 h3c fork 若基於舊 upstream_refs，行號級 patch 需重對位。
