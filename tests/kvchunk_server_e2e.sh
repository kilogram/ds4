#!/usr/bin/env bash
# GPU end-to-end check of ds4-server --kv-chunk-store
# (docs/design/kv-chunk-store.md).  It needs a GPU and a Qwen3.8 model, so it
# is not part of the check.  It needs bash, curl and coreutils only.
set -u -o pipefail

usage() {
    cat <<'USAGE'
Usage: tests/kvchunk_server_e2e.sh SERVER MODEL DIR

Starts SERVER (a ds4-server binary) on MODEL with --kv-chunk-store in DIR,
which must be an empty directory, and runs six scenarios against it:

  1  conv A, cold: a long system prompt and user turn; system-end, prefill-cut
     and turn-end saves with text keys
  2  conv B evicts A: an evict save of A
  3  A continues: a hit at A's end with a head; few tokens replayed
  4  a fork from A's first turn: a hit at the shared prefix
  5  a clean stop and a restart on DIR, then A continues: a hit after the scan
  6  a truncated middle chunk, a restart, A again: the scan drops the chunk, a
     hit at an ancestor, no crash, and the prefill writes the chunk again

It prints a pass/fail table and exits 1 when a scenario fails.  Prompts are
synthetic.  Sampling is greedy with few tokens.  Logs and responses stay in a
work directory, printed at the end.

Environment:
  DS4_E2E_ARGS="--gpu-devices 0"   extra server options (shell-split)
  DS4_E2E_PORT=18431
  DS4_E2E_CTX=32768
  DS4_E2E_INTERVAL=2048            --kv-cache-continued-interval-tokens
  DS4_E2E_PREFILL_CHUNK=512        prefill chunk; cuts fall on its boundaries
  DS4_E2E_SPACE_MB=8192            --kv-disk-space-mb (a quarter is for heads)
  DS4_E2E_LINES=100                system prompt lines; the user turn has 2x
  DS4_E2E_MAX_TOKENS=16
  DS4_E2E_REPLAY_MAX=256           most tokens a continuation may replay
  DS4_E2E_START_TIMEOUT=900        seconds to wait for the server to listen
  DS4_E2E_MODEL_ID=qwen3.8-flash-next
USAGE
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
if [[ $# -ne 3 ]]; then usage >&2; exit 2; fi
server=$1
model=$2
dir=$3
if [[ ! -x $server ]]; then echo "kvchunk-e2e: $server is not executable" >&2; exit 2; fi
if [[ ! -d $dir ]] || [[ -n $(ls -A "$dir") ]]; then
    echo "kvchunk-e2e: $dir must be an empty directory" >&2
    exit 2
fi

port=${DS4_E2E_PORT:-18431}
ctx=${DS4_E2E_CTX:-32768}
interval=${DS4_E2E_INTERVAL:-2048}
prefill_chunk=${DS4_E2E_PREFILL_CHUNK:-512}
space_mb=${DS4_E2E_SPACE_MB:-8192}
n_lines=${DS4_E2E_LINES:-100}
max_tokens=${DS4_E2E_MAX_TOKENS:-16}
replay_max=${DS4_E2E_REPLAY_MAX:-256}
start_timeout=${DS4_E2E_START_TIMEOUT:-900}
model_id=${DS4_E2E_MODEL_ID:-qwen3.8-flash-next}
work=$(mktemp -d "${TMPDIR:-/tmp}/kvchunk-e2e.XXXXXX")

pid=
log=
mark=0
trap '[[ -n $pid ]] && kill -TERM "$pid" 2>/dev/null' EXIT

# ---- server ----

# start_server LOG: start the server, wait until it listens.
start_server() {
    log=$1
    mark=0
    # DS4_E2E_ARGS is shell-split on purpose: it holds extra server options.
    "$server" -m "$model" --host 127.0.0.1 --port "$port" --ctx "$ctx" \
        --kv-disk-dir "$dir" --kv-chunk-store --kv-disk-space-mb "$space_mb" \
        --kv-cache-continued-interval-tokens "$interval" \
        --prefill-chunk "$prefill_chunk" ${DS4_E2E_ARGS:-} >"$log" 2>&1 &
    pid=$!
    local waited=0
    until curl -sf -o /dev/null "http://127.0.0.1:$port/v1/models"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            wait "$pid"
            echo "kvchunk-e2e: server exited during start (rc=$?); see $log" >&2
            pid=
            return 1
        fi
        if ((waited >= start_timeout)); then
            echo "kvchunk-e2e: server not listening after ${start_timeout}s; see $log" >&2
            stop_server
            return 1
        fi
        sleep 2
        waited=$((waited + 2))
    done
}

# stop_server: SIGTERM, then the server's exit status.
stop_server() {
    [[ -n $pid ]] || return 0
    kill -TERM "$pid" 2>/dev/null
    wait "$pid"
    local rc=$?
    pid=
    return $rc
}

alive() { [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; }

# ---- log lines ----

mark_log() { mark=$(wc -l <"$log"); }

# lines_with PATTERN: log lines after the mark that contain PATTERN.
lines_with() {
    local line
    while IFS= read -r line; do
        [[ $line == *"$1"* ]] && printf '%s\n' "$line"
    done < <(tail -n +"$((mark + 1))" "$log")
}

# wait_line PATTERN SECONDS: wait for a log line after the mark.  Saves at a
# turn end run after the reply is sent, so they can trail the response.
wait_line() {
    local i
    for ((i = 0; i < $2; i++)); do
        [[ -n $(lines_with "$1") ]] && return 0
        sleep 1
    done
    return 1
}

# field LINE KEY: the value of KEY=VALUE in a log line.
field() {
    local re="(^|[[:space:]])$2=([^[:space:]]*)"
    [[ $1 =~ $re ]] && printf '%s' "${BASH_REMATCH[2]}"
}

# ---- requests ----

# lines PREFIX FROM COUNT: JSON-escaped synthetic ASCII lines.
lines() {
    local i
    for ((i = $2; i < $2 + $3; i++)); do
        printf '%s %05d: depot %d sends %d crates of part %d to depot %d.\\n' \
            "$1" "$i" $((i % 13)) $((i * 7 % 997)) $((i * 31 % 1009)) $((i % 17))
    done
}

msg() { printf '{"role":"%s","content":"%s"}' "$1" "$2"; }

# chat NAME MESSAGES: post a chat completion.  Sets http, prompt, cached,
# reply (JSON-escaped, to send back as is) and resp (the response file).
chat() {
    local body="$work/$1.request.json" s
    resp="$work/$1.response.json"
    printf '{"model":"%s","messages":[%s],"temperature":0,"max_tokens":%d,"stream":false,"chat_template_kwargs":{"enable_thinking":false}}' \
        "$model_id" "$2" "$max_tokens" >"$body"
    mark_log
    http=$(curl -sS -o "$resp" -w '%{http_code}' --max-time 1800 \
        -H 'Content-Type: application/json' --data-binary @"$body" \
        "http://127.0.0.1:$port/v1/chat/completions") || http=000
    prompt=-1 cached=-1 reply=
    [[ -s $resp ]] || return 0
    s=$(<"$resp")
    local re_p='"prompt_tokens":([0-9]+)' re_c='"cached_tokens":([0-9]+)'
    local re_r='"content":"(([^"\\]|\\.)*)"'
    [[ $s =~ $re_p ]] && prompt=${BASH_REMATCH[1]}
    [[ $s =~ $re_c ]] && cached=${BASH_REMATCH[1]}
    [[ $s =~ $re_r ]] && reply=${BASH_REMATCH[1]}
    return 0
}

# load_line: the request's chunk-store load line; sets st, n_tok, head_end.
load_line() {
    local l
    l=$(lines_with "kv chunk load " | tail -n 1)
    st=$(field "$l" status) n_tok=$(field "$l" n_tokens) head_end=$(field "$l" head_end)
    st=${st:-none} n_tok=${n_tok:--1} head_end=${head_end:--1}
}

# ---- results ----

names=() verdicts=() details=()
ok=1 why=
begin() { ok=1 why=; }
# expect WHAT TEST...: a failed test marks the scenario failed.
expect() {
    local what=$1
    shift
    if ! "$@" 2>/dev/null; then ok=0 why+="${why:+; }$what"; fi
}
record() {
    names+=("$1")
    if ((ok)); then verdicts+=(PASS); else verdicts+=(FAIL); fi
    details+=("$2${why:+ | failed: $why}")
}
skip() { names+=("$1"); verdicts+=(FAIL); details+=("not run: $2"); }
no_save_failures() { [[ -z $(lines_with "kv chunk save failed") ]]; }

# kvc_path: the root-first chain of the chunk file with the largest end.
# Sets path (hashes) and start_of.  Header fields: start at 8, end at 12
# (little endian, as od reads them on x86), parent hash at 48.
declare -A start_of end_of parent_of
kvc_path() {
    local f h s e leaf= best=-1 cur i
    start_of=() end_of=() parent_of=() path=()
    for f in "$dir"/*.kvc; do
        [[ -e $f ]] || continue
        h=${f##*/}
        h=${h%.kvc}
        read -r s e < <(od -An -tu4 -j8 -N8 "$f")
        start_of[$h]=$s end_of[$h]=$e
        parent_of[$h]=$(od -An -tx1 -j48 -N32 "$f" | tr -d ' \n')
        if ((e > best)); then best=$e leaf=$h; fi
    done
    cur=$leaf
    i=0
    while [[ -n $cur && -n ${start_of[$cur]+x} ]] && ((i++ < 10000)); do
        path=("$cur" "${path[@]}")
        ((start_of[$cur] == 0)) && break
        cur=${parent_of[$cur]}
    done
}

# ---- prompts ----

sys_text="You keep a shipping ledger. Answer in one short sentence.\\n$(lines Rule 0 "$n_lines")"
user1="Here is today's ledger.\\n$(lines Entry 0 $((2 * n_lines)))Which depot sends the most crates?"
fork1="Here is today's ledger.\\n$(lines Entry 0 "$n_lines")Name the first depot only."
a1="$(msg system "$sys_text"),$(msg user "$user1")"
b1="$(msg system "You are terse."),$(msg user "Say hi.")"
fork="$(msg system "$sys_text"),$(msg user "$fork1")"

echo "kvchunk-e2e: work dir $work"

# ---- run 1: scenarios 1-4 ----

if ! start_server "$work/run1.log"; then
    for n in 1 2 3 4 5 6; do skip "scenario $n" "first server start failed"; done
else
    store_line=$(lines_with "kv chunk store dir=")
    fallback=$(lines_with "using the kv cache store")

    # 1: conv A, cold.
    begin
    chat a1 "$a1"
    r1=$reply p1=$prompt
    wait_line "trigger=turn-end" 120
    load_line
    sys_l=$(lines_with "trigger=system-end" | tail -n 1)
    sys_end=$(field "$sys_l" end)
    sys_end=${sys_end:--1}
    mapfile -t cuts < <(lines_with "trigger=prefill-cut")
    keyed_cuts=0
    for l in "${cuts[@]}"; do [[ $(field "$l" key) == yes ]] && keyed_cuts=$((keyed_cuts + 1)); done
    turn_l=$(lines_with "trigger=turn-end" | tail -n 1)
    expect "chunk store open" test -n "$store_line"
    expect "no fallback line" test -z "$fallback"
    expect "http 200" test "$http" = 200
    expect "load miss" test "$st" = miss
    expect "prompt > 2 intervals" test "$p1" -gt $((2 * interval))
    expect "cached 0" test "$cached" -eq 0
    expect "system-end saved with key" test "$(field "$sys_l" key)" = yes
    expect "system-end has head" test "$(field "$sys_l" head)" = yes
    expect ">= 2 keyed prefill cuts" test "$keyed_cuts" -ge 2
    expect "turn-end saved with key" test "$(field "$turn_l" key)" = yes
    expect "no save failures" no_save_failures
    record "1 conv A cold" "prompt=$p1 system_end=$sys_end cuts=${#cuts[@]} keyed=$keyed_cuts"

    # 2: conv B evicts A.
    begin
    chat b1 "$b1"
    load_line
    evict_l=$(lines_with "trigger=evict" | tail -n 1)
    evict_end=$(field "$evict_l" end)
    evict_end=${evict_end:--1}
    expect "http 200" test "$http" = 200
    expect "evict saved" test -n "$evict_l"
    expect "evict end >= A prompt" test "$evict_end" -ge "$p1"
    expect "B load miss" test "$st" = miss
    expect "no save failures" no_save_failures
    record "2 conv B evicts A" "evict_end=$evict_end kind=$(field "$evict_l" kind) head=$(field "$evict_l" head)"

    # 3: A continues.
    begin
    a2="$a1,$(msg assistant "$r1"),$(msg user "Add one more ledger entry.")"
    chat a2 "$a2"
    r2=$reply p2=$prompt c2=$cached
    wait_line "trigger=turn-end" 120
    load_line
    expect "http 200" test "$http" = 200
    expect "load hit" test "$st" = hit
    expect "head loaded" test "$head_end" -gt 0
    expect "cached = head_end" test "$c2" -eq "$head_end"
    expect "replay <= $replay_max" test $((p2 - c2)) -le "$replay_max"
    expect "no save failures" no_save_failures
    record "3 A continues" "prompt=$p2 n_tokens=$n_tok head_end=$head_end cached=$c2 replay=$((p2 - c2))"

    # 4: a fork from A's first turn.
    begin
    chat fork "$fork"
    pf=$prompt cf=$cached
    wait_line "trigger=turn-end" 120
    load_line
    evict_l=$(lines_with "trigger=evict" | tail -n 1)
    expect "http 200" test "$http" = 200
    expect "A evicted" test "$(field "$evict_l" end)" -ge "$p2"
    expect "load hit" test "$st" = hit
    expect "hit >= system end" test "$n_tok" -ge "$sys_end"
    expect "hit < fork prompt" test "$n_tok" -lt "$pf"
    expect "head loaded" test "$head_end" -gt 0
    expect "cached = head_end" test "$cf" -eq "$head_end"
    expect "no save failures" no_save_failures
    record "4 fork from first turn" "prompt=$pf n_tokens=$n_tok head_end=$head_end cached=$cf"

    # 5: a clean stop, a restart, A continues.
    begin
    mark_log
    stop_server
    rc=$?
    shut_l=$(lines_with "trigger=shutdown" | tail -n 1)
    expect "stop rc 0" test "$rc" -eq 0
    expect "shutdown saved" test -n "$shut_l"
    if start_server "$work/run2.log"; then
        store_line=$(lines_with "kv chunk store dir=")
        entries=$(field "$store_line" entries)
        a3="$a2,$(msg assistant "$r2"),$(msg user "Which depot was first?")"
        chat a3 "$a3"
        p3=$prompt c3=$cached
        wait_line "trigger=turn-end" 120
        load_line
        expect "scan found entries" test "${entries:-0}" -gt 0
        expect "http 200" test "$http" = 200
        expect "load hit" test "$st" = hit
        expect "head loaded" test "$head_end" -gt 0
        expect "cached = head_end" test "$c3" -eq "$head_end"
        expect "replay <= $replay_max" test $((p3 - c3)) -le "$replay_max"
        expect "no save failures" no_save_failures
        record "5 restart, A continues" "entries=${entries:-?} heads=$(field "$store_line" heads) prompt=$p3 n_tokens=$n_tok head_end=$head_end replay=$((p3 - c3))"

        # 6: a truncated middle chunk.
        begin
        stop_server
        rc=$?
        expect "stop rc 0" test "$rc" -eq 0
        kvc_path
        m=${#path[@]}
        if ((m < 3)); then
            ok=0 why="chain of $m chunks; needs 3"
            record "6 truncated middle chunk" "chain=$m"
        else
            mid=${path[m / 2]}
            t_start=${start_of[$mid]}
            f="$dir/$mid.kvc"
            size=$(stat -c %s "$f")
            n_files=${#start_of[@]}
            truncate -s $((size / 2)) "$f"
            if start_server "$work/run3.log"; then
                store_line=$(lines_with "kv chunk store dir=")
                entries=$(field "$store_line" entries)
                drop_l=$(lines_with "deleted $mid.kvc")
                chat a3-again "$a3"
                load_line
                expect "truncated file dropped" test -n "$drop_l"
                expect "scan: one entry fewer" test "${entries:--1}" -eq $((n_files - 1))
                expect "http 200" test "$http" = 200
                expect "load hit" test "$st" = hit
                expect "hit at an ancestor" test "$n_tok" -le "$t_start"
                expect "server alive" alive
                stop_server
                rc=$?
                expect "stop rc 0" test "$rc" -eq 0
                # The prefill from the ancestor cuts at the same positions, so
                # it writes the same chunk again under the same name.
                expect "file written again" test "$(stat -c %s "$f")" -eq "$size"
                record "6 truncated middle chunk" "chain=$m cut=[$t_start,${end_of[$mid]}) files=$n_files entries=${entries:-?} n_tokens=$n_tok head_end=$head_end"
            else
                ok=0 why="restart failed"
                record "6 truncated middle chunk" "chain=$m cut=[$t_start,${end_of[$mid]})"
            fi
        fi
    else
        ok=0 why+="${why:+; }restart failed"
        record "5 restart, A continues" ""
        skip "6 truncated middle chunk" "restart failed"
    fi
fi

# ---- table ----

failed=0
printf '\n%-3s %-28s %-5s %s\n' "#" scenario result detail
for i in "${!names[@]}"; do
    printf '%-3d %-28s %-5s %s\n' $((i + 1)) "${names[$i]}" "${verdicts[$i]}" "${details[$i]}"
    [[ ${verdicts[$i]} == PASS ]] || failed=1
done
echo "kvchunk-e2e: logs and responses in $work"
exit $failed
