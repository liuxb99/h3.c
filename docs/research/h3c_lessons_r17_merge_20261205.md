# h3c 教訓：合併源碼後 bare `make` 可能留下過期 `./h3`（2026-12-05，R17 合併當日實災）

## 教訓（唯一條）

合併源碼變更後，於 root Makefile 直接跑 **bare `make`** 可能只印 `scripts/iq1s_cpu_ref_lib.o up to date` 就結束，`./h3` 二進位仍是**舊檔**（mtime 未更新、`--help` 查不到新 flag）——依賴目標/時間戳判斷在跨 worktree 合併場景不可靠。

**規則**：合併後一律**顯式** `make -j4 h3`，並以 `./h3 --help | grep <新flag>` 驗證新符號確實存在，才算建置完成。

## 今日實例

R17（`57b7196d6`，`--dump-cond`/`--cond-file`/`--unload-te-after-encode`）合併後 bare `make` 即出現上述症狀；20:38 顯式 `make -j4 h3` 重建後 `--help` 才見新 flag。oracle waiter（`tools/verify_r17_oracle_queued.sh`）若拿舊 `./h3` 排隊，跑出的會是不含 lifecycle flags 的無效證據。
