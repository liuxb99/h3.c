# rgov small-class admission (2026-12-06) — 0-ALLOW 死鎖修復

FACT(源碼級): Strata 常駐 62.6GB wired → committed(≈111GB)>warn(102.4) 且 avail_frac(≈0.11)<0.20 恒真，
generic gate 全史 2678 判定 0 ALLOW（rgov.py gate(); IMG-AUDIT bdaf237 互印）。
先例(FACT, docs/evidence/h3_image_baseline_20261206): 2.4GB RSS Metal 圖片工作與 Strata 零衝突共存（Strata RSS 反降、sha 恆定）。

修復(最小、未降任何 DENY 硬閘): gate() 末尾新增 small-class 層——僅當
concurrency_class=="small" 且 peak_ram+peak_metal <= small_job_max_gb(=8, 對齊用戶 #8)、
swap 增長持平(≤0.05GB/min)、compressed ≤ warn、swap_used ≤ hard25、swapfile_cnt < warn、
disk 儲備 OK、可回收頭寸(free+inactive+purgeable) ≥ max(1.5×need, 8GB) 時
QUEUE→ALLOW。heavy/Metal wired 序列化、swap hard、swapfile 上限、DENY 全部不動；永不 eviction。

回歸(gate_regression_20261206_smallclass.json, 部署後 pid9747 首個ALLOW):
heavy 40/35 → DENY(同前) | 200/60 → DENY | small 4/2 → **ALLOW(首次)** | small 10/6 超額 → QUEUE |
無 class 宣告 2/0 → QUEUE(須誠實 opt-in) | small 5/3=8GB → ALLOW(配置 live-reload)
Strata 前/後: /v1/models sha 恆 f38e9802779e、pid 55912 未重啟(RSS 抖動 +48KB/1s=正常推理)。
代碼: rgov.py DEF_CONF 增 small_class_gate/small_job_max_gb/small_min_headroom_gb; gate() 末段 small 層。
