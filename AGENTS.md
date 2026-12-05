

# Strata 8080 永久保護令（2026-12-04，用戶 John Liu 最高優先級，僅用戶本人可豁免）
Strata 8080 = 核心 LLM 推理服務、Mac Studio 正式 AI 基礎設施（RDC 維護）。任何研發不得影響它。
1. 嚴禁（自動化一律禁止，僅用戶明確授權可例外）：停止/卸載/重啟/kill Strata 及其視覺引擎與相關進程；修改其模型、KV Cache、Context、slots、Metal 記憶體配置、啟動參數；修改其 LaunchAgent、KeepAlive、healthcheck、看門狗；governor/manager/cron/任何子代理自動操作 Strata；為釋放記憶體而停 Strata。腳本層閘門：維護窗口腳本預設 RETIRED，需用戶本人 export PERMIT_STRATA_OPS=1。
2. 研發只在剩餘資源内进行：只用剩餘 CPU/Metal/RAM；不足時縮小模型、降解析度、減幀數、分層、分塊對拍、低記憶體分時（per-block admit）；優先最小 GGUF 做數學驗證；不得為過閘造假數據或降低安全門檻；完整模型放不下就記 BLOCKED_RESOURCE 轉做其他可執行研發，不得無限排隊。
3. 調度機制：governor registry 中 strata 標記 protected/ops_policy=user_only；rgov 本身唯讀+閘門（無 kill/launchctl，已稽核 CLEAN）；wired>warn 時 heavy/Metal 任務一律 QUEUE 序列化（heavy_wired_gate）；stale-swap credit：swap 持平/下降且 avail、compressed 健康且 free 足以容納任務時，冻结的 swap 殘值不再計入 warn（hard 25GB 與 swapfile_cnt 上限保留）。巡檢/cron 模型跟隨主模型設定，每輪動態核對 8080 /v1/models，不得自動切換。
4. 回歸證據：/admit 四情境（heavy DENY、200GB DENY、medium/light 誠實判定、Strata 進程與 health 前後零變化）見 h3c repo docs/evidence/h3_r08_maint_20261203/gate_regression_20261204.json。
