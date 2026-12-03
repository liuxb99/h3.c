#!/bin/bash
# R08b B-enhanced maintenance-window manager (no-LLM closed loop):
# slots-idle -> bootout Strata (health first) -> measure -> engine arm via gate
# -> postwatch close -> chain (serial) -> head_emu -> restore Strata -> verify -> commit+push.
set -u
# RETIRED 2026-12-04 by user directive (Strata permanent protection): automation may never
# stop/unload/restart Strata. Re-arming this window requires USER to export PERMIT_STRATA_OPS=1.
if [ "${PERMIT_STRATA_OPS:-0}" != "1" ]; then echo "RETIRED: Strata ops forbidden (2026-12-04 directive)"; exit 0; fi
cd /Users/cyliu99/AI/h3c_mac_20261125/h3c || exit 1
EV=docs/evidence/h3_r08_maint_20261203
GLOG=docs/evidence/h3_r08_emu_block0_20261201/gate_dispatch.log
DUMP=/Volumes/SSD2T/tmp/h3_r08b_fixrope_ACref
LOG=$EV/manager.log
say(){ echo "$(date '+%F %T') $*" >> "$LOG"; }
UA=$(id -u)
memdump(){ { echo "== $(date '+%F %T')"; memory_pressure -Q | grep -o 'percentage: [0-9]*';
  sysctl -n vm.swapusage; vm_stat | awk '/wired|free|active/compress/{print}' | head -4;
  top -l1 -n0 | awk '/PhysMem/{print}'; } >> "$1" 2>&1; }
osac(){ osascript -e "do shell script \"$1 2>&1\"" || true; }

say "MANAGER START window=B-enhanced"
# Phase 1: wait slots idle (3 consecutive idle samples, 60s apart; cap 25min)
IDLE=0
for i in $(seq 1 25); do
  B=$(curl -s -m 5 http://127.0.0.1:8080/slots 2>/dev/null | grep -c '"is_processing": true')
  if [ "${B:-1}" = "0" ]; then IDLE=$((IDLE+1)); else IDLE=0; fi
  [ $IDLE -ge 3 ] && break
  sleep 60
done
[ $IDLE -ge 3 ] && say "SLOTS_IDLE after ${i}min" || say "SLOT_BUSY_TIMEOUT forced proceed (busy=$B)"
say "mem before unload: $(sysctl -n vm.swapusage)"

# Phase 2: bootout health check then server (clean SIGTERM path; launchd job removed -> no respawn)
BASE_G=$(wc -l < "$GLOG" 2>/dev/null || echo 0)
osac "/bin/launchctl bootout gui/$UA/com.cyliu99.strata.health"
osac "/bin/launchctl bootout gui/$UA/com.strata.server"
say "BOOTTOUT issued (health+server)"
for i in $(seq 1 24); do
  P=$(ps ax -o pid,command | grep -E "serve/server.py|strata-rdc-fused/build-rdc/strata|strata-vision" | grep -v grep | grep -vcE "grep")
  [ "$P" = "0" ] && break
  sleep 10
done
if [ "$P" != "0" ]; then
  ps ax -o pid,command | grep -E "serve/server.py|build-rdc/strata --serve|strata-vision" | grep -v grep | awk '{print $1}' | xargs kill -9 2>/dev/null
  say "FORCED_KILL strata procs after 240s grace"
fi
sleep 20
memdump $EV/post_unload_mem.txt
say "UNLOADED mem: $(sysctl -n vm.swapusage) pressure=$(memory_pressure -Q | grep -o 'percentage: [0-9]*')"

# Phase 2.5: arm the auto-closer (waits up to 24h for the dump marker, then verdict+velocity+commit)
pgrep -f r08b_postwatch.sh >/dev/null 2>&1 || { nohup bash scripts/r08b_postwatch.sh >/dev/null 2>&1 & say "POSTWATCH_ARMED pid=$!"; }

# Phase 3: engine arm (serialize; wait gate GO on existing dispatcher, relaunch if dead)
DISP=$(ps ax -o pid,command | grep gate_dispatch_r08b | grep -v grep | awk '{print $1}' | head -1)
if [ -z "$DISP" ]; then
  nohup bash scratch/sol/gate_dispatch_r08b.sh >> "$EV/engine_dispatcher.log" 2>&1 &
  say "DISPATCHER_RELAUNCHED pid=$!"
fi
GOT_GO=0; ENGRC=na
for i in $(seq 1 60); do
  if awk -v b="$BASE_G" 'NR>b' "$GLOG" 2>/dev/null | grep -q "GO -> launching"; then GOT_GO=1; break; fi
  sleep 30
done
[ $GOT_GO = 1 ] && say "ENGINE_ARM GO at ~$((i*30/60))min" || say "ENGINE_ARM_NO_GO_30MIN skip engine"
ENGFAIL=0
if [ $GOT_GO = 1 ]; then
  for i in $(seq 1 210); do
    [ -f "$DUMP/meta.txt" ] && ! ps ax -o command | grep -q "[.]/h3 -d MiniMax" && ENGRC=done && break
    if ! ps ax -o command | grep -q "[.]/h3 -d MiniMax" && [ $i -gt 40 ] && [ ! -f "$DUMP/meta.txt" ]; then ENGRC=crashed; ENGFAIL=1; break; fi
    sleep 60
  done
  say "ENGINE_ARM exit_state=$ENGRC swap=$(sysctl -n vm.swapusage)"
  # postwatch close: wait for the armed closer to finish its one cycle, cap 30min
  for i in $(seq 1 30); do
    pgrep -f r08b_postwatch.sh >/dev/null 2>&1 || break
    sleep 60
  done
  say "POSTWATCH_CYCLE_OVER $(tail -2 docs/evidence/h3_r08_emu_block0_20261201/r08b_postwatch.log 2>/dev/null | head -c 220)"
fi

# Phase 4: chain (serial, direct exec — Metal gone, RAM ample; resume-safe skips)
( nice bash scratch/sol/r08b_refrope_chain.sh > "$EV/chain_manager.log" 2>&1; echo "chain rc=$?" >> "$EV/chain_manager.log" ) &
CP=$!
LASTT=$(stat -f %m "$EV/chain_manager.log" 2>/dev/null || echo 0); STALL=0; CHAINRC=timeout
for i in $(seq 1 720); do
  if ! kill -0 $CP 2>/dev/null; then CHAINRC=$(grep -o "chain rc=[0-9]*" "$EV/chain_manager.log" | tail -1 | cut -d= -f2); CHAINRC=${CHAINRC:-1}; break; fi
  T=$(stat -f %m "$EV/chain_manager.log" 2>/dev/null || echo 0)
  if [ "$T" = "$LASTT" ]; then STALL=$((STALL+1)); else STALL=0; LASTT=$T; fi
  [ $STALL -ge 45 ] && { kill -9 $CP 2>/dev/null; say "CHAIN_STALLKILL 45min no progress"; CHAINRC=stalled; break; }
  sleep 60
done
say "CHAIN_DONE rc=$CHAINRC $(grep -c CHAIN_B "$EV/chain_manager.log" 2>/dev/null) blocks, b49=$(ls -la /Volumes/SSD2T/tmp/h3_r08_emu/refrope_b49_out.npy 2>/dev/null | awk '{print $5}')"

# Phase 4b: head_emu on chained b49
HEADRC=na
if [ -f /Volumes/SSD2T/tmp/h3_r08_emu/refrope_b49_out.npy ]; then
  nice /Users/cyliu99/.venvs/h3c-emu/bin/python3 scripts/r08b_head_emu.py --b49 /Volumes/SSD2T/tmp/h3_r08_emu/refrope_b49_out.npy --out-npy "$EV/REFROPE_HEAD_PREDICTION_velocity.npy" --out-json "$EV/REFROPE_HEAD_PREDICTION.json" >> "$EV/head_emu.log" 2>&1
  HEADRC=$?
  say "HEAD_EMU rc=$HEADRC $(cat "$EV/REFROPE_HEAD_PREDICTION.json" 2>/dev/null | head -c 300)"
fi

# Phase 5: restore Strata + verify
osac "/bin/launchctl bootstrap gui/$UA /Users/cyliu99/Library/LaunchAgents/com.strata.server.plist"
say "BOOTSTRAP server"
LOADED=0
for i in $(seq 1 40); do
  curl -s -m 5 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"loaded": true' && { LOADED=1; break; }
  sleep 30
done
say "SERVER_LOADED=$LOADED after $((i/2))min"
TX=na; VI=na
if [ $LOADED = 1 ]; then
  TX=$(curl -s -m 120 http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{"model":"qwen3.8-flash-next-gsq-rco-iq3_xxs","messages":[{"role":"user","content":"Reply with the single word: pong"}],"max_tokens":8}' | grep -o '"content":"[^"]*"' | head -1)
  VI=$(curl -s -m 180 http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{"model":"qwen3.8-flash-next-gsq-rco-iq3_xxs","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}},{"type":"text","text":"Reply with the single word: ok"}]}],"max_tokens":16}' | grep -o '"content":"[^"]*"' | head -1)
  SL=$(curl -s -m 5 http://127.0.0.1:8080/slots | head -c 200)
fi
osac "/bin/launchctl bootstrap gui/$UA /Users/cyliu99/Library/LaunchAgents/com.cyliu99.strata.health.plist"
say "TEXT_TEST=$TX VISION_TEST=$VI"
memdump $EV/post_restore_mem.txt
say "RESTORED swap=$(sysctl -n vm.swapusage)"

# Phase 6: close evidence
RLINE="- $(date '+%F %T') B-enhanced maintenance window closed: unload verified (see post_unload_mem.txt), engine_arm=$ENGRC, chain=$CHAINRC, head_emu=$HEADRC, strata restored loaded=$LOADED text='$TX' vision='$VI' (manager.log full log)"
echo "$RLINE" >> docs/evidence/h3_rounds_20261129.md
git add -A docs/evidence scripts/r08b_head_emu.py 2>/dev/null
git commit -q -m "R08b maint window closed: engine=$ENGRC chain=$CHAINRC head=$HEADRC strata_loaded=$LOADED" 2>>"$LOG" && git push -q origin HEAD:docs/evidence/h3_r08_emu 2>>"$LOG" && say "COMMIT_PUSH ok $(git rev-parse --short HEAD)" || say "COMMIT_PUSH FAILED"
say "MANAGER_END engine=$ENGRC chain=$CHAINRC head=$HEADRC loaded=$LOADED"
