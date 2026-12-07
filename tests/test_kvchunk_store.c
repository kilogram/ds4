/* Tests of the file layer of the disk KV chunk store (ds4_kvchunk_store.c).
 *
 * Plain C: no GPU, no model.  Each test runs in a fresh mkdtemp directory
 * with a fake engine.  The fake's rows blob is a function of each position
 * and its token id, and its head blob is a function of the token list, so a
 * load that hands the engine wrong bytes, wrong ranges or wrong tokens
 * fails.  The test computes file names with its own SHA-256 chain and checks
 * the disk directly: names, headers, sizes, mtimes and rule 6.
 *
 * After the example tests come tests of gaps the examples cannot reach by
 * chance (write failure at every byte, a clock that steps back, other state
 * identities, names that are directories), and a randomized model test: a
 * seeded world of three sessions with random saves, loads, rewinds, reopens,
 * clock steps back, engine failures, small budgets and outside faults (a
 * file deleted, cut at any byte, lengthened or of another version).  An
 * oracle reads the directory with its own parser of the documented layout
 * and checks S1-S8 and rules 1-8 against the disk.  The oracle, the
 * generator and a coverage gate have tests of their own.
 *
 *   test_kvchunk_store                   everything above, fixed seeds
 *   test_kvchunk_store model             the model alone
 *     KVCHUNK_MODEL_SEED=N               one seed (add KVCHUNK_MODEL_STEPS=N)
 *     KVCHUNK_MODEL_COUNT=N              N seeds from the first: a longer hunt
 *     KVCHUNK_MODEL_VERBOSE=1            print what the seeds reached
 *   KVCHUNK_KNOWN_DEFECTS=1 test_kvchunk_store
 *                                        defects found and not yet fixed; this
 *                                        run must fail until they are */

#include "ds4_kvchunk_store.h"
#include "ds4_sha256.h"

#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int failures;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        failures++; \
    } \
} while (0)

#define NEW DS4_KVCHUNK_SAVE_NEW
#define SAME DS4_KVCHUNK_SAVE_SAME
#define EXISTS DS4_KVCHUNK_SAVE_EXISTS
#define CUT DS4_KVCHUNK_TRIGGER_PREFILL_CUT
#define EVICT DS4_KVCHUNK_TRIGGER_EVICT
#define SHUTDOWN DS4_KVCHUNK_TRIGGER_SHUTDOWN
#define HIT DS4_KVCHUNK_STORE_HIT
#define MISS DS4_KVCHUNK_STORE_MISS
#define FAILED DS4_KVCHUNK_STORE_FAILED

#define MAXT 256
#define ROW 16            /* rows bytes per token */
#define ROWS_HDR 8        /* the fake rows blob starts with from, to */
#define HEAD 1024         /* head bytes: the T rule asks for one every 64 tokens */
#define BIG (1ull << 40)  /* a budget that never binds */
/* A keyed chunk of 20 tokens without a tool map: header, ids, rows. */
#define CHUNK20 (136 + 4 * 20 + ROWS_HDR + ROW * 20)
#define T0 1800000000ull  /* a multiple of 60 */

static char err[512];

/* ---- bytes, hashes, tokens, text ---- */

static void put32(uint8_t *p, uint32_t v) {
    for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}

static void put64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}

static uint32_t get32(const uint8_t *p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) v |= (uint32_t)p[i] << (8 * i);
    return v;
}

static uint64_t get64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}

static bool zero(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (p[i]) return false;
    }
    return true;
}

/* The token hash, computed here and not by the module: SHA-256 of prev and
 * the ids as 4-byte little endian values. */
static ds4_kvchunk_hash th(const ds4_kvchunk_hash *prev, const int *ids, uint32_t n) {
    ds4_sha256 c;
    ds4_sha256_init(&c);
    ds4_sha256_update(&c, prev->b, sizeof(prev->b));
    for (uint32_t i = 0; i < n; i++) {
        uint8_t b[4];
        put32(b, (uint32_t)ids[i]);
        ds4_sha256_update(&c, b, 4);
    }
    ds4_kvchunk_hash h;
    ds4_sha256_final(&c, h.b);
    return h;
}

static ds4_kvchunk_hash hval(uint8_t v) {
    ds4_kvchunk_hash h;
    memset(h.b, v, sizeof(h.b));
    return h;
}

static void seq(int *t, uint32_t n, uint32_t seed) {
    for (uint32_t i = 0; i < n; i++) {
        t[i] = (int)((seed * 7919u + i * 104729u + seed * i * 31u) % 99991u);
    }
}

/* The text of a token list: each id and a space, so the text of a prefix is
 * a prefix of the text. */
typedef struct {
    char b[MAXT * 8 + 32];
    size_t n;
} text_buf;

static void text_of(const int *t, uint32_t n, const char *tail, text_buf *out) {
    out->n = 0;
    for (uint32_t i = 0; i < n; i++) {
        out->n += (size_t)snprintf(out->b + out->n, sizeof(out->b) - out->n, "%d ", t[i]);
    }
    out->n += (size_t)snprintf(out->b + out->n, sizeof(out->b) - out->n, "%s", tail);
}

static ds4_kvchunk_hash text_hash(const text_buf *t) {
    ds4_kvchunk_hash h;
    ds4_sha256 c;
    ds4_sha256_init(&c);
    ds4_sha256_update(&c, t->b, t->n);
    ds4_sha256_final(&c, h.b);
    return h;
}

static uint64_t at(int minute) {
    return T0 + 60ull * (uint64_t)minute + 17;
}

static long long clock_at(int minute) {
    return (long long)(T0 + 60ull * (uint64_t)minute);
}

/* ---- the fake engine ---- */

typedef struct {
    int tok[MAXT];       /* the token list; rows [0, pos) hold tok[0, pos) */
    uint32_t pos;
    bool valid;
    bool loading;        /* between begin and head */
    uint32_t loaded;     /* rows [0, loaded) arrived */
    int fail_rows;       /* 1: half the blob, then an error; 2: half, then 0 */
    bool fail_head;      /* half the blob, then an error */
    bool fail_load_rows;
    bool fail_load_head;
    int begins, rows_loads, head_loads;
} fake;

static void prefill(fake *s, const int *t, uint32_t n) {
    memcpy(s->tok, t, n * sizeof(*t));
    s->pos = n;
    s->valid = true;
}

static void row_encode(uint8_t b[ROW], uint32_t pos, int tok) {
    put32(b, (uint32_t)tok);
    put32(b + 4, pos);
    for (int k = 8; k < ROW; k++) b[k] = (uint8_t)(pos * 31u + (uint32_t)tok * 7u + k * 13u);
}

static uint64_t tokens_digest(const int *t, uint32_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint32_t i = 0; i < n; i++) {
        h ^= (uint32_t)t[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

static int fk_fail(fake *s, char *e, size_t el, const char *msg) {
    s->loading = false;
    s->valid = false;
    snprintf(e, el, "fake: %s", msg);
    return 1;
}

static uint64_t fk_rows_bytes(void *sv, uint32_t from, uint32_t to) {
    (void)sv;
    return from <= to ? ROWS_HDR + (uint64_t)ROW * (to - from) : 0;
}

static uint64_t fk_head_bytes(void *sv) {
    (void)sv;
    return HEAD;
}

static uint64_t fk_row_bytes_per_token(void *sv) {
    (void)sv;
    return ROW;
}

static int fk_cursor(void *sv, uint32_t *pos) {
    fake *s = sv;
    if (!s->valid) return 1;
    *pos = s->pos;
    return 0;
}

static int fk_save_rows(void *sv, FILE *fp, uint32_t from, uint32_t to, char *e, size_t el) {
    fake *s = sv;
    if (!s->valid || from > to || to > s->pos) {
        snprintf(e, el, "fake: rows [%u, %u) past the cursor", from, to);
        return 1;
    }
    size_t total = (size_t)fk_rows_bytes(s, from, to);
    uint8_t *b = malloc(total);
    put32(b, from);
    put32(b + 4, to);
    for (uint32_t i = from; i < to; i++) row_encode(b + ROWS_HDR + ROW * (i - from), i, s->tok[i]);
    size_t n = s->fail_rows ? total / 2 : total;
    size_t w = fwrite(b, 1, n, fp);
    free(b);
    if (w != n) {
        snprintf(e, el, "fake: rows write");
        return 1;
    }
    if (s->fail_rows == 1) {
        snprintf(e, el, "fake: injected rows failure");
        return 1;
    }
    return 0;
}

static int fk_save_head(void *sv, FILE *fp, char *e, size_t el) {
    fake *s = sv;
    if (!s->valid) {
        snprintf(e, el, "fake: no state");
        return 1;
    }
    uint8_t b[HEAD];
    memset(b, 0, sizeof(b));
    put32(b, s->pos);
    put64(b + 4, tokens_digest(s->tok, s->pos));
    size_t n = s->fail_head ? HEAD / 2 : HEAD;
    if (fwrite(b, 1, n, fp) != n || s->fail_head) {
        snprintf(e, el, "fake: injected head failure");
        return 1;
    }
    return 0;
}

static int fk_load_begin(void *sv, char *e, size_t el) {
    (void)e;
    (void)el;
    fake *s = sv;
    s->begins++;
    s->valid = false;
    s->loading = true;
    s->loaded = 0;
    return 0;
}

static int fk_load_rows(void *sv, FILE *fp, uint32_t from, uint32_t to, uint64_t bytes,
                        char *e, size_t el) {
    fake *s = sv;
    s->rows_loads++;
    if (s->fail_load_rows) return fk_fail(s, e, el, "injected rows load failure");
    if (!s->loading || from != s->loaded || to > MAXT || bytes != fk_rows_bytes(s, from, to)) {
        return fk_fail(s, e, el, "rows out of order");
    }
    uint8_t h[ROWS_HDR];
    if (fread(h, 1, sizeof(h), fp) != sizeof(h) || get32(h) != from || get32(h + 4) != to) {
        return fk_fail(s, e, el, "rows of another range");
    }
    for (uint32_t i = from; i < to; i++) {
        uint8_t b[ROW], want[ROW];
        if (fread(b, 1, ROW, fp) != ROW) return fk_fail(s, e, el, "short rows");
        int tok = (int)get32(b);
        row_encode(want, i, tok);
        if (memcmp(b, want, ROW) != 0) return fk_fail(s, e, el, "bad row");
        s->tok[i] = tok;
    }
    s->loaded = to;
    return 0;
}

static int fk_load_head(void *sv, FILE *fp, uint64_t bytes, const int *tokens,
                        uint32_t n, char *e, size_t el) {
    fake *s = sv;
    s->head_loads++;
    if (s->fail_load_head) return fk_fail(s, e, el, "injected head load failure");
    if (!s->loading || bytes != HEAD || n != s->loaded) {
        return fk_fail(s, e, el, "head out of order");
    }
    for (uint32_t i = 0; i < n; i++) {
        if (tokens[i] != s->tok[i]) return fk_fail(s, e, el, "tokens are not the rows'");
    }
    uint8_t b[HEAD];
    if (fread(b, 1, HEAD, fp) != HEAD) return fk_fail(s, e, el, "short head");
    if (get32(b) != n || get64(b + 4) != tokens_digest(tokens, n)) {
        return fk_fail(s, e, el, "head of other tokens");
    }
    s->loading = false;
    s->valid = true;
    s->pos = n;
    return 0;
}

static const ds4_kvchunk_store_engine FAKE = {
    fk_rows_bytes, fk_head_bytes, fk_row_bytes_per_token, fk_cursor,
    fk_save_rows, fk_save_head, fk_load_begin, fk_load_rows, fk_load_head,
};

/* ---- fixture: one directory, one store ---- */

typedef struct {
    char dir[512];
    ds4_kvchunk_store *st;
    ds4_kvchunk_hash root;
    uint64_t chunk_budget, head_budget;
    int warnings;
    int rule6_warnings;                  /* "rule 6 broken on disk" logged */
    const ds4_kvchunk_store_engine *eng; /* another engine table; NULL: the fake */
    /* Live chains for every save; none: the saving chain alone. */
    const ds4_kvchunk_chain *live[4];
    size_t n_live;
} fixture;

static void fx_log(void *ud, ds4_kvchunk_store_log_level level, const char *msg) {
    fixture *f = ud;
    if (level == DS4_KVCHUNK_STORE_LOG_WARNING) f->warnings++;
    if (strstr(msg, "rule 6 broken")) f->rule6_warnings++;
}

static void fx_init(fixture *f, uint64_t chunk_budget, uint64_t head_budget) {
    memset(f, 0, sizeof(*f));
    const char *tmp = getenv("TMPDIR");
    snprintf(f->dir, sizeof(f->dir), "%s/kvchunk-store-XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(f->dir)) {
        perror("mkdtemp");
        exit(1);
    }
    f->root = hval(0x5a);
    f->chunk_budget = chunk_budget;
    f->head_budget = head_budget;
}

static void fx_open(fixture *f) {
    ds4_kvchunk_store_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dir = f->dir;
    cfg.root = f->root;
    cfg.chunk_budget = f->chunk_budget;
    cfg.head_budget = f->head_budget;
    cfg.engine = f->eng ? *f->eng : FAKE;
    cfg.log = fx_log;
    cfg.log_ud = f;
    f->st = ds4_kvchunk_store_open(&cfg, err, sizeof(err));
    if (!f->st) {
        fprintf(stderr, "FAIL open %s: %s\n", f->dir, err);
        exit(1);
    }
}

static void fx_close(fixture *f) {
    ds4_kvchunk_store_close(f->st);
    f->st = NULL;
}

static void fx_done(fixture *f) {
    if (f->st) fx_close(f);
    DIR *d = opendir(f->dir);
    if (d) {
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            if (strcmp(de->d_name, ".") && strcmp(de->d_name, "..")) {
                unlinkat(dirfd(d), de->d_name, 0);
            }
        }
        closedir(d);
    }
    rmdir(f->dir);
}

static void name_of(const ds4_kvchunk_hash *h, bool head, char out[80]) {
    for (int i = 0; i < DS4_KVCHUNK_HASH_BYTES; i++) sprintf(out + 2 * i, "%02x", h->b[i]);
    strcpy(out + 64, head ? ".kvh" : ".kvc");
}

static void path_of(const fixture *f, const char *name, char out[700]) {
    snprintf(out, 700, "%s/%s", f->dir, name);
}

static bool stat_name(const fixture *f, const char *name, struct stat *sb) {
    char p[700];
    path_of(f, name, p);
    return stat(p, sb) == 0;
}

static bool on_disk(const fixture *f, const ds4_kvchunk_hash *h, bool head) {
    char name[80];
    struct stat sb;
    name_of(h, head, name);
    return stat_name(f, name, &sb);
}

static long long disk_mtime(const fixture *f, const ds4_kvchunk_hash *h, bool head) {
    char name[80];
    struct stat sb;
    name_of(h, head, name);
    return stat_name(f, name, &sb) ? (long long)sb.st_mtim.tv_sec : -1;
}

static long long disk_size(const fixture *f, const ds4_kvchunk_hash *h, bool head) {
    char name[80];
    struct stat sb;
    name_of(h, head, name);
    return stat_name(f, name, &sb) ? (long long)sb.st_size : -1;
}

static size_t count_suffix(const fixture *f, const char *suffix) {
    size_t n = 0, sl = strlen(suffix);
    DIR *d = opendir(f->dir);
    struct dirent *de;
    while (d && (de = readdir(d)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l >= sl && !strcmp(de->d_name + l - sl, suffix)) n++;
    }
    if (d) closedir(d);
    return n;
}

static void write_file(const fixture *f, const char *name, const void *b, size_t n,
                       long long mtime) {
    char p[700];
    path_of(f, name, p);
    FILE *fp = fopen(p, "wb");
    if (!fp || fwrite(b, 1, n, fp) != n || fclose(fp) != 0) {
        perror(p);
        exit(1);
    }
    struct timespec ts[2] = {{(time_t)mtime, 0}, {(time_t)mtime, 0}};
    utimensat(AT_FDCWD, p, ts, 0);
}

static uint8_t *read_file(const fixture *f, const ds4_kvchunk_hash *h, bool head, size_t *n) {
    char name[80], p[700];
    name_of(h, head, name);
    path_of(f, name, p);
    FILE *fp = fopen(p, "rb");
    if (!fp) {
        *n = 0;
        return NULL;
    }
    uint8_t *b = malloc(1 << 16);
    *n = fread(b, 1, 1 << 16, fp);
    fclose(fp);
    return b;
}

/* Cut the last byte off a file, keeping its mtime. */
static void cut_one(const fixture *f, const ds4_kvchunk_hash *h, bool head) {
    char name[80], p[700];
    name_of(h, head, name);
    path_of(f, name, p);
    struct stat sb;
    if (stat(p, &sb) != 0 || truncate(p, sb.st_size - 1) != 0) {
        perror(p);
        exit(1);
    }
    struct timespec ts[2] = {sb.st_atim, sb.st_mtim};
    utimensat(AT_FDCWD, p, ts, 0);
}

static void unlink_file(const fixture *f, const ds4_kvchunk_hash *h, bool head) {
    char name[80], p[700];
    name_of(h, head, name);
    path_of(f, name, p);
    CHECK(unlink(p) == 0);
}

/* Rule 6 on disk, read from the files and not from the index: a chunk's
 * parent, when its file exists, is at least as new as the chunk. */
static void check_rule6(const fixture *f) {
    DIR *d = opendir(f->dir);
    struct dirent *de;
    while (d && (de = readdir(d)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l != 68 || strcmp(de->d_name + 64, ".kvc")) continue;
        char p[700];
        path_of(f, de->d_name, p);
        FILE *fp = fopen(p, "rb");
        uint8_t b[136];
        size_t n = fp ? fread(b, 1, sizeof(b), fp) : 0;
        if (fp) fclose(fp);
        if (n != sizeof(b) || memcmp(b, "DSKC", 4) || b[4] != 1 || get32(b + 8) == 0) continue;
        ds4_kvchunk_hash parent;
        memcpy(parent.b, b + 48, sizeof(parent.b));
        struct stat child;
        long long pm = disk_mtime(f, &parent, false);
        if (pm >= 0 && stat(p, &child) == 0) CHECK(pm >= (long long)child.st_mtim.tv_sec);
    }
    if (d) closedir(d);
}

static void check_index(const fixture *f) {
    bool ok = ds4_kvchunk_check(ds4_kvchunk_store_index(f->st), err, sizeof(err));
    if (!ok) fprintf(stderr, "index check: %s\n", err);
    CHECK(ok);
}

static ds4_kvchunk_stats stats(const fixture *f) {
    ds4_kvchunk_stats s;
    ds4_kvchunk_stats_get(ds4_kvchunk_store_index(f->st), &s);
    return s;
}

/* Save s->tok[0, pos) with the text of those tokens as its key when keyed. */
static bool save(fixture *f, fake *s, ds4_kvchunk_chain *ch, uint32_t pos,
                 ds4_kvchunk_trigger trigger, bool keyed, const char *tool, uint64_t now,
                 ds4_kvchunk_store_save_result *r) {
    text_buf t;
    text_of(s->tok, pos, "", &t);
    const ds4_kvchunk_chain *self[1] = {ch};
    ds4_kvchunk_store_save_args a;
    memset(&a, 0, sizeof(a));
    a.session = s;
    a.chain = ch;
    a.tokens = s->tok;
    a.n_tokens = s->pos;
    a.pos = pos;
    a.trigger = trigger;
    if (keyed) {
        a.text = t.b;
        a.text_len = t.n;
        a.tool_map = tool;
        a.tool_map_len = tool ? strlen(tool) : 0;
    }
    a.live = f->n_live ? f->live : self;
    a.n_live = f->n_live ? f->n_live : 1;
    a.now = now;
    return ds4_kvchunk_store_save(f->st, &a, r, err, sizeof(err));
}

/* Load for a request whose text is the text of t[0, n) and a tail. */
static ds4_kvchunk_store_load_status load(fixture *f, fake *s, ds4_kvchunk_chain *ch,
                                          const int *t, uint32_t n, uint64_t now,
                                          ds4_kvchunk_store_load_result *r) {
    text_buf q;
    text_of(t, n, "next", &q);
    return ds4_kvchunk_store_load(f->st, s, ch, q.b, q.n, now, r, err, sizeof(err));
}

static bool same_ids(const int *a, const int *b, uint32_t n) {
    return memcmp(a, b, n * sizeof(*a)) == 0;
}

/* ---- tests ---- */

/* Saves over several chunks and heads, a reopen, and loads into a fresh
 * session: names, layout, sizes, mtimes, the tokens, the tool map. */
static void test_round_trip(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int t[100];
    seq(t, 100, 1);
    ds4_kvchunk_hash h20 = th(&f.root, t, 20), h40 = th(&h20, t + 20, 20);
    ds4_kvchunk_hash h60 = th(&h40, t + 40, 20), h100 = th(&h60, t + 60, 40);
    const char *tool = "tool-map-100";
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;

    prefill(&s, t, 20);
    CHECK(save(&f, &s, ch, 20, CUT, true, NULL, at(0), &r));
    CHECK(r.kind == NEW && r.start == 0 && r.end == 20 && r.chunk_written && !r.head_written);
    CHECK(r.chunk_bytes_written == CHUNK20 && r.head_bytes_written == 0);
    prefill(&s, t, 40);
    CHECK(save(&f, &s, ch, 40, EVICT, false, NULL, at(1), &r));
    CHECK(r.kind == NEW && r.chunk_written && r.head_written);
    CHECK(r.chunk_bytes_written == CHUNK20 && r.head_bytes_written == 32 + HEAD);
    prefill(&s, t, 60);
    CHECK(save(&f, &s, ch, 60, CUT, true, NULL, at(2), &r));
    CHECK(r.kind == NEW && r.chunk_written && !r.head_written);
    /* At an existing checkpoint only the head is written. */
    CHECK(save(&f, &s, ch, 60, EVICT, true, NULL, at(3), &r));
    CHECK(r.kind == SAME && !r.chunk_written && r.head_written);
    CHECK(r.chunk_bytes_written == 0 && r.head_bytes_written == 32 + HEAD);
    prefill(&s, t, 100);
    CHECK(save(&f, &s, ch, 100, SHUTDOWN, true, tool, at(4), &r));
    CHECK(r.kind == NEW && r.start == 60 && r.chunk_written && r.head_written);
    /* A position below the tip is refused and writes nothing. */
    CHECK(!save(&f, &s, ch, 20, EVICT, true, NULL, at(4), &r));

    CHECK(count_suffix(&f, ".kvc") == 4 && count_suffix(&f, ".kvh") == 3);
    CHECK(count_suffix(&f, ".tmp") == 0);
    CHECK(on_disk(&f, &h20, false) && on_disk(&f, &h40, false));
    CHECK(on_disk(&f, &h60, false) && on_disk(&f, &h100, false));
    CHECK(!on_disk(&f, &h20, true) && on_disk(&f, &h40, true));
    CHECK(on_disk(&f, &h60, true) && on_disk(&f, &h100, true));
    CHECK(disk_size(&f, &h20, false) == CHUNK20);
    CHECK(disk_size(&f, &h100, false) ==
          136 + 4 * 40 + ROWS_HDR + ROW * 40 + (long long)strlen(tool));
    CHECK(disk_size(&f, &h40, true) == 32 + HEAD);
    /* Each save touched its ancestors to its own minute (S4). */
    CHECK(disk_mtime(&f, &h20, false) == clock_at(4));
    CHECK(disk_mtime(&f, &h60, false) == clock_at(4));
    CHECK(disk_mtime(&f, &h100, false) == clock_at(4));
    CHECK(disk_mtime(&f, &h40, true) == clock_at(1));
    CHECK(disk_mtime(&f, &h60, true) == clock_at(3));
    CHECK(disk_mtime(&f, &h100, true) == clock_at(4));

    /* The chunk layout of the header comment. */
    size_t n;
    uint8_t *b = read_file(&f, &h20, false, &n);
    text_buf t20;
    text_of(t, 20, "", &t20);
    ds4_kvchunk_hash x20 = text_hash(&t20);
    CHECK(n == CHUNK20 && !memcmp(b, "DSKC", 4) && b[4] == 1 && b[5] == 1 && !b[6] && !b[7]);
    CHECK(get32(b + 8) == 0 && get32(b + 12) == 20);
    CHECK(get32(b + 16) == 0 && zero(b + 20, 12) && get32(b + 32) == 20 && zero(b + 36, 12));
    CHECK(!memcmp(b + 48, f.root.b, 32));
    CHECK(get64(b + 80) == t20.n && !memcmp(b + 88, x20.b, 32));
    CHECK(get64(b + 120) == ROWS_HDR + ROW * 20 && get64(b + 128) == 0);
    for (uint32_t i = 0; i < 20; i++) CHECK(get32(b + 136 + 4 * i) == (uint32_t)t[i]);
    free(b);
    b = read_file(&f, &h40, false, &n);
    CHECK(b && b[5] == 0 && get64(b + 80) == 0 && zero(b + 88, 32));
    CHECK(!memcmp(b + 48, h20.b, 32) && get32(b + 16) == 20);
    free(b);
    b = read_file(&f, &h100, true, &n);
    CHECK(n == 32 + HEAD && !memcmp(b, "DSKH", 4) && b[4] == 1 && zero(b + 5, 3));
    CHECK(get32(b + 8) == 100 && zero(b + 12, 12) && get64(b + 24) == HEAD);
    free(b);
    b = read_file(&f, &h100, false, &n);
    CHECK(b && !memcmp(b + n - strlen(tool), tool, strlen(tool)));
    free(b);

    fx_close(&f);
    fx_open(&f);
    check_index(&f);
    ds4_kvchunk_stats ss = stats(&f);
    CHECK(ss.entries == 4 && ss.heads == 3 && ss.foreign == 0);

    fake s2 = {0};
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_load_result lr;
    text_buf t100;
    text_of(t, 100, "", &t100);
    CHECK(load(&f, &s2, ch2, t, 100, at(10), &lr) == HIT);
    CHECK(lr.n_tokens == 100 && lr.head_end == 100 && lr.text_len == t100.n);
    CHECK(lr.tokens && same_ids(lr.tokens, t, 100));
    CHECK(lr.tool_map_len == strlen(tool) && !memcmp(lr.tool_map, tool, strlen(tool)));
    CHECK(lr.files_dropped == 0 && err[0] == 0);
    CHECK(s2.valid && s2.pos == 100 && same_ids(s2.tok, t, 100));
    CHECK(s2.begins == 1 && s2.rows_loads == 4 && s2.head_loads == 1);
    CHECK(ds4_kvchunk_chain_len(ch2) == 4);
    CHECK(ds4_kvchunk_chain_check(ds4_kvchunk_store_index(f.st), ch2, err, sizeof(err)));
    ds4_kvchunk_store_load_result_free(&lr);
    /* The load touched its path and the head it used, nothing else. */
    CHECK(disk_mtime(&f, &h20, false) == clock_at(10));
    CHECK(disk_mtime(&f, &h100, false) == clock_at(10));
    CHECK(disk_mtime(&f, &h100, true) == clock_at(10));
    CHECK(disk_mtime(&f, &h40, true) == clock_at(1));
    CHECK(disk_mtime(&f, &h60, true) == clock_at(3));
    check_rule6(&f);

    /* A shorter request matches the keyed chunk at 60, without a tool map. */
    fake s3 = {0};
    ds4_kvchunk_chain *ch3 = ds4_kvchunk_chain_new();
    CHECK(load(&f, &s3, ch3, t, 60, at(11), &lr) == HIT);
    CHECK(lr.n_tokens == 60 && lr.head_end == 60 && lr.tool_map == NULL && lr.tool_map_len == 0);
    CHECK(s3.valid && s3.pos == 60 && s3.rows_loads == 3);
    ds4_kvchunk_store_load_result_free(&lr);

    /* An unrelated request misses and leaves the session alone. */
    int u[30];
    seq(u, 30, 99);
    fake s4 = {0};
    CHECK(load(&f, &s4, ch3, u, 30, at(12), &lr) == MISS);
    CHECK(s4.begins == 0 && lr.tokens == NULL);
    ds4_kvchunk_store_load_result_free(&lr);
    CHECK(ds4_kvchunk_store_load(f.st, &s4, ch3, NULL, 0, at(12), &lr, err, sizeof(err)) == MISS);
    check_index(&f);

    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_chain_free(ch2);
    ds4_kvchunk_chain_free(ch3);
    fx_done(&f);
}

/* The best match has no head at its end: the load stops at the older head,
 * and the result gives the ids to replay. */
static void test_resume_older_head(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int t[60];
    seq(t, 60, 2);
    ds4_kvchunk_hash h30 = th(&f.root, t, 30), h60 = th(&h30, t + 30, 30);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 30);
    CHECK(save(&f, &s, ch, 30, EVICT, true, NULL, at(0), &r) && r.head_written);
    prefill(&s, t, 60);
    CHECK(save(&f, &s, ch, 60, CUT, true, NULL, at(1), &r) && !r.head_written);
    CHECK(!on_disk(&f, &h60, true));

    fake s2 = {0};
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_load_result lr;
    CHECK(load(&f, &s2, ch2, t, 60, at(2), &lr) == HIT);
    CHECK(lr.head_end == 30 && lr.n_tokens == 60 && same_ids(lr.tokens, t, 60));
    CHECK(s2.valid && s2.pos == 30 && same_ids(s2.tok, t, 30));
    CHECK(s2.begins == 1 && s2.rows_loads == 1 && s2.head_loads == 1);
    /* The caller replays [head_end, n_tokens); the adopted chain then saves
     * a head at 60 and no chunk. */
    prefill(&s2, lr.tokens, lr.n_tokens);
    CHECK(save(&f, &s2, ch2, 60, EVICT, true, NULL, at(3), &r));
    CHECK(r.kind == SAME && r.head_written && !r.chunk_written);
    CHECK(on_disk(&f, &h60, true) && count_suffix(&f, ".kvc") == 2);
    ds4_kvchunk_store_load_result_free(&lr);
    check_index(&f);
    check_rule6(&f);
    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_chain_free(ch2);
    fx_done(&f);
}

/* Two chains share a 40-token prefix: one chunk on disk for it, and each
 * request loads its own branch. */
static void test_fork(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int a[60], b[70];
    seq(a, 40, 3);
    memcpy(b, a, 40 * sizeof(int));
    seq(a + 40, 20, 4);
    seq(b + 40, 30, 5);
    CHECK(a[40] != b[40]);
    ds4_kvchunk_hash p40 = th(&f.root, a, 40);
    ds4_kvchunk_hash a60 = th(&p40, a + 40, 20), b70 = th(&p40, b + 40, 30);
    fake sa = {0}, sb = {0};
    ds4_kvchunk_chain *ca = ds4_kvchunk_chain_new(), *cb = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&sa, a, 40);
    CHECK(save(&f, &sa, ca, 40, EVICT, true, NULL, at(0), &r) && r.kind == NEW);
    prefill(&sa, a, 60);
    CHECK(save(&f, &sa, ca, 60, EVICT, true, NULL, at(1), &r) && r.kind == NEW);
    prefill(&sb, b, 40);
    CHECK(save(&f, &sb, cb, 40, EVICT, true, NULL, at(2), &r));
    CHECK(r.kind == EXISTS && !r.chunk_written && !r.head_written);
    prefill(&sb, b, 70);
    CHECK(save(&f, &sb, cb, 70, EVICT, true, NULL, at(3), &r));
    CHECK(r.kind == NEW && r.start == 40);
    CHECK(count_suffix(&f, ".kvc") == 3 && count_suffix(&f, ".kvh") == 3);
    CHECK(on_disk(&f, &a60, false) && on_disk(&f, &b70, false));

    ds4_kvchunk_store_load_result lr;
    fake s1 = {0}, s2 = {0}, s3 = {0};
    ds4_kvchunk_chain *c1 = ds4_kvchunk_chain_new();
    CHECK(load(&f, &s1, c1, a, 60, at(4), &lr) == HIT);
    CHECK(lr.n_tokens == 60 && lr.head_end == 60 && same_ids(s1.tok, a, 60));
    ds4_kvchunk_store_load_result_free(&lr);
    CHECK(load(&f, &s2, c1, b, 70, at(5), &lr) == HIT);
    CHECK(lr.n_tokens == 70 && lr.head_end == 70 && same_ids(s2.tok, b, 70));
    ds4_kvchunk_store_load_result_free(&lr);
    /* A third branch matches the shared prefix only. */
    int c[45];
    memcpy(c, a, 40 * sizeof(int));
    seq(c + 40, 5, 6);
    CHECK(load(&f, &s3, c1, c, 45, at(6), &lr) == HIT);
    CHECK(lr.n_tokens == 40 && lr.head_end == 40 && s3.pos == 40);
    ds4_kvchunk_store_load_result_free(&lr);
    check_index(&f);
    check_rule6(&f);
    ds4_kvchunk_chain_free(ca);
    ds4_kvchunk_chain_free(cb);
    ds4_kvchunk_chain_free(c1);
    fx_done(&f);
}

/* Cut-short files are dropped by the scan, and orphan heads with them. */
static void test_short_at_scan(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int t[40];
    seq(t, 40, 7);
    ds4_kvchunk_hash h20 = th(&f.root, t, 20), h40 = th(&h20, t + 20, 20);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 20);
    CHECK(save(&f, &s, ch, 20, EVICT, true, NULL, at(0), &r));
    prefill(&s, t, 40);
    CHECK(save(&f, &s, ch, 40, EVICT, true, NULL, at(1), &r));
    fx_close(&f);
    cut_one(&f, &h40, false);
    cut_one(&f, &h20, true);
    f.warnings = 0;
    fx_open(&f);
    CHECK(on_disk(&f, &h20, false) && !on_disk(&f, &h20, true));
    CHECK(!on_disk(&f, &h40, false) && !on_disk(&f, &h40, true));
    CHECK(f.warnings >= 3);
    ds4_kvchunk_stats ss = stats(&f);
    CHECK(ss.entries == 1 && ss.heads == 0);
    check_index(&f);

    /* No head is left: the match loads nothing and gives the ids. */
    fake s2 = {0};
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_load_result lr;
    CHECK(load(&f, &s2, ch2, t, 40, at(2), &lr) == HIT);
    CHECK(lr.head_end == 0 && lr.n_tokens == 20 && same_ids(lr.tokens, t, 20));
    CHECK(s2.begins == 0);
    ds4_kvchunk_store_load_result_free(&lr);
    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_chain_free(ch2);
    fx_done(&f);
}

/* Files cut short while the store is open are dropped by the load that
 * reads them, and the load falls back to the next match. */
static void test_short_at_load(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int t[40];
    seq(t, 40, 8);
    ds4_kvchunk_hash h20 = th(&f.root, t, 20), h40 = th(&h20, t + 20, 20);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 20);
    CHECK(save(&f, &s, ch, 20, EVICT, true, NULL, at(0), &r));
    prefill(&s, t, 40);
    CHECK(save(&f, &s, ch, 40, EVICT, true, NULL, at(1), &r));

    cut_one(&f, &h40, true);
    fake s2 = {0};
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_load_result lr;
    CHECK(load(&f, &s2, ch2, t, 40, at(2), &lr) == HIT);
    CHECK(lr.files_dropped == 1 && lr.head_end == 20 && lr.n_tokens == 40);
    CHECK(s2.valid && s2.pos == 20 && s2.begins == 1);
    CHECK(!on_disk(&f, &h40, true) && on_disk(&f, &h40, false));
    ds4_kvchunk_store_load_result_free(&lr);
    check_index(&f);

    cut_one(&f, &h40, false);
    fake s3 = {0};
    ds4_kvchunk_chain *ch3 = ds4_kvchunk_chain_new();
    CHECK(load(&f, &s3, ch3, t, 40, at(3), &lr) == HIT);
    CHECK(lr.files_dropped == 1 && lr.head_end == 20 && lr.n_tokens == 20);
    CHECK(s3.valid && s3.pos == 20);
    CHECK(!on_disk(&f, &h40, false) && on_disk(&f, &h20, false) && on_disk(&f, &h20, true));
    ds4_kvchunk_store_load_result_free(&lr);
    check_index(&f);

    /* An id changed in place, size kept: the ids no longer give the name. */
    char name[80], p[700];
    name_of(&h20, false, name);
    path_of(&f, name, p);
    FILE *fp = fopen(p, "r+b");
    CHECK(fp && fseek(fp, 136, SEEK_SET) == 0 && fputc(0x7f, fp) == 0x7f && fclose(fp) == 0);
    fake s4 = {0};
    ds4_kvchunk_chain *ch4 = ds4_kvchunk_chain_new();
    CHECK(load(&f, &s4, ch4, t, 40, at(4), &lr) == MISS);
    CHECK(lr.files_dropped == 1 && s4.begins == 0 && strstr(err, "do not give") != NULL);
    CHECK(!on_disk(&f, &h20, false) && !on_disk(&f, &h20, true));
    ds4_kvchunk_store_load_result_free(&lr);
    check_index(&f);
    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_chain_free(ch2);
    ds4_kvchunk_chain_free(ch3);
    ds4_kvchunk_chain_free(ch4);
    fx_done(&f);
}

/* A middle chunk goes missing: its descendants cannot be reached, stay on
 * disk to age out, and the lookup falls back to a keyed ancestor. */
static void test_missing_middle(void) {
    for (int reopen = 0; reopen < 2; reopen++) {
        fixture f;
        fx_init(&f, BIG, BIG);
        fx_open(&f);
        int t[60];
        seq(t, 60, 9);
        ds4_kvchunk_hash h20 = th(&f.root, t, 20), h40 = th(&h20, t + 20, 20);
        ds4_kvchunk_hash h60 = th(&h40, t + 40, 20);
        fake s = {0};
        ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
        ds4_kvchunk_store_save_result r;
        prefill(&s, t, 20);
        CHECK(save(&f, &s, ch, 20, EVICT, true, NULL, at(0), &r));
        prefill(&s, t, 40);
        CHECK(save(&f, &s, ch, 40, CUT, false, NULL, at(1), &r) && !r.head_written);
        prefill(&s, t, 60);
        CHECK(save(&f, &s, ch, 60, EVICT, true, NULL, at(2), &r));
        if (reopen) fx_close(&f);
        unlink_file(&f, &h40, false);
        if (reopen) fx_open(&f);

        fake s2 = {0};
        ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
        ds4_kvchunk_store_load_result lr;
        CHECK(load(&f, &s2, ch2, t, 60, at(3), &lr) == HIT);
        CHECK(lr.n_tokens == 20 && lr.head_end == 20 && s2.pos == 20);
        CHECK(lr.files_dropped == (reopen ? 0u : 1u));
        CHECK(on_disk(&f, &h60, false) && on_disk(&f, &h60, true));
        ds4_kvchunk_stats ss = stats(&f);
        CHECK(ss.entries == 2);
        ds4_kvchunk_store_load_result_free(&lr);
        check_index(&f);
        ds4_kvchunk_chain_free(ch);
        ds4_kvchunk_chain_free(ch2);
        fx_done(&f);
    }
}

/* A chunk or head that exists but cannot be opened (a symlink loop gives
 * ELOOP) stays on disk and in the index: the load skips each match that
 * reads it.  Once the file opens again, the next load uses it. */
static void test_unopenable(void) {
    for (int head = 0; head < 2; head++) {
        fixture f;
        fx_init(&f, BIG, BIG);
        fx_open(&f);
        int t[40];
        seq(t, 40, 10);
        ds4_kvchunk_hash h20 = th(&f.root, t, 20), h40 = th(&h20, t + 20, 20);
        fake s = {0};
        ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
        ds4_kvchunk_store_save_result r;
        prefill(&s, t, 20);
        CHECK(save(&f, &s, ch, 20, EVICT, true, NULL, at(0), &r));
        prefill(&s, t, 40);
        CHECK(save(&f, &s, ch, 40, EVICT, true, NULL, at(1), &r));
        ds4_kvchunk_stats before = stats(&f);

        char name[80], p[700], side[710];
        name_of(&h40, head, name);
        path_of(&f, name, p);
        snprintf(side, sizeof(side), "%s.side", p);
        CHECK(rename(p, side) == 0 && symlink(name, p) == 0);
        fake s2 = {0};
        ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
        ds4_kvchunk_store_load_result lr;
        f.warnings = 0;
        CHECK(load(&f, &s2, ch2, t, 40, at(2), &lr) == HIT);
        CHECK(lr.files_dropped == 0 && lr.head_end == 20 && lr.n_tokens == 20);
        CHECK(s2.valid && s2.pos == 20 && f.warnings >= 1);
        struct stat sb;
        CHECK(lstat(p, &sb) == 0 && S_ISLNK(sb.st_mode));
        CHECK(on_disk(&f, &h40, !head));
        ds4_kvchunk_stats after = stats(&f);
        CHECK(after.entries == before.entries && after.heads == before.heads);
        ds4_kvchunk_store_load_result_free(&lr);
        check_index(&f);

        CHECK(unlink(p) == 0 && rename(side, p) == 0);
        fake s3 = {0};
        ds4_kvchunk_chain *ch3 = ds4_kvchunk_chain_new();
        CHECK(load(&f, &s3, ch3, t, 40, at(3), &lr) == HIT);
        CHECK(lr.files_dropped == 0 && lr.head_end == 40 && lr.n_tokens == 40);
        CHECK(s3.valid && s3.pos == 40);
        ds4_kvchunk_store_load_result_free(&lr);
        check_index(&f);
        check_rule6(&f);
        ds4_kvchunk_chain_free(ch);
        ds4_kvchunk_chain_free(ch2);
        ds4_kvchunk_chain_free(ch3);
        fx_done(&f);
    }
}

/* Files of another version count for space, are never candidates, and are
 * the first to go; an orphan head goes at open whatever its version. */
static void test_foreign(void) {
    fixture f;
    fx_init(&f, 5000 + CHUNK20 - 1, BIG);
    ds4_kvchunk_hash hf = hval(0x77), hg = hval(0x88);
    char name[80];
    uint8_t buf[5000];
    memset(buf, 0xee, sizeof(buf));
    memcpy(buf, "DSKC", 4);
    buf[4] = 2;
    name_of(&hf, false, name);
    write_file(&f, name, buf, sizeof(buf), clock_at(-60));
    memcpy(buf, "DSKH", 4);
    name_of(&hf, true, name);
    write_file(&f, name, buf, 100, clock_at(-60));
    name_of(&hg, true, name);
    write_file(&f, name, buf, 100, clock_at(-60));
    fx_open(&f);
    ds4_kvchunk_stats ss = stats(&f);
    CHECK(ss.entries == 1 && ss.foreign == 1 && ss.chunk_bytes == 5000);
    CHECK(ss.heads == 1 && ss.head_bytes == 100);
    CHECK(on_disk(&f, &hf, false) && on_disk(&f, &hf, true) && !on_disk(&f, &hg, true));
    check_index(&f);

    int t[20];
    seq(t, 20, 10);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 20);
    CHECK(save(&f, &s, ch, 20, CUT, true, NULL, at(0), &r));
    CHECK(r.chunk_written && r.files_deleted == 1);
    CHECK(!on_disk(&f, &hf, false) && !on_disk(&f, &hf, true));
    ss = stats(&f);
    CHECK(ss.entries == 1 && ss.foreign == 0 && ss.heads == 0);
    check_index(&f);
    ds4_kvchunk_chain_free(ch);
    fx_done(&f);
}

/* A small budget: the reclaim deletes the dead chain, never a live one,
 * and refuses a save it cannot make room for.  Rule 6 holds on disk. */
static void test_reclaim(void) {
    fixture f;
    fx_init(&f, 4 * CHUNK20, BIG);
    fx_open(&f);
    int m[60], d[60], l[60];
    seq(m, 60, 11);
    seq(d, 60, 12);
    seq(l, 60, 13);
    ds4_kvchunk_hash m20 = th(&f.root, m, 20), m40 = th(&m20, m + 20, 20);
    ds4_kvchunk_hash d20 = th(&f.root, d, 20), d40 = th(&d20, d + 20, 20);
    ds4_kvchunk_hash l20 = th(&f.root, l, 20), l40 = th(&l20, l + 20, 20);
    ds4_kvchunk_hash l60 = th(&l40, l + 40, 20);
    fake sm = {0}, sd = {0}, sl = {0};
    ds4_kvchunk_chain *cm = ds4_kvchunk_chain_new(), *cd = ds4_kvchunk_chain_new();
    ds4_kvchunk_chain *cl = ds4_kvchunk_chain_new();
    f.live[0] = cm;
    f.live[1] = cd;
    f.live[2] = cl;
    f.n_live = 3;
    ds4_kvchunk_store_save_result r;
    /* M is live and older than D; D then dies. */
    prefill(&sm, m, 20);
    CHECK(save(&f, &sm, cm, 20, CUT, true, NULL, at(0), &r));
    prefill(&sm, m, 40);
    CHECK(save(&f, &sm, cm, 40, CUT, true, NULL, at(1), &r));
    prefill(&sd, d, 20);
    CHECK(save(&f, &sd, cd, 20, CUT, true, NULL, at(2), &r));
    prefill(&sd, d, 40);
    CHECK(save(&f, &sd, cd, 40, CUT, true, NULL, at(3), &r) && r.files_deleted == 0);
    f.live[1] = cl;
    f.n_live = 2;
    check_rule6(&f);

    prefill(&sl, l, 20);
    CHECK(save(&f, &sl, cl, 20, CUT, true, NULL, at(4), &r) && r.files_deleted == 1);
    CHECK(!on_disk(&f, &d40, false) && on_disk(&f, &d20, false));
    CHECK(on_disk(&f, &m20, false) && on_disk(&f, &m40, false) && on_disk(&f, &l20, false));
    check_rule6(&f);
    prefill(&sl, l, 40);
    CHECK(save(&f, &sl, cl, 40, CUT, true, NULL, at(5), &r) && r.files_deleted == 1);
    CHECK(!on_disk(&f, &d20, false) && on_disk(&f, &l40, false));
    check_rule6(&f);
    /* Only live files are left: no room, and nothing is written. */
    prefill(&sl, l, 60);
    CHECK(!save(&f, &sl, cl, 60, CUT, true, NULL, at(6), &r));
    CHECK(r.files_deleted == 0 && strstr(err, "no room") != NULL);
    CHECK(!on_disk(&f, &l60, false) && count_suffix(&f, ".tmp") == 0);
    CHECK(on_disk(&f, &m20, false) && on_disk(&f, &m40, false));
    CHECK(on_disk(&f, &l20, false) && on_disk(&f, &l40, false));
    CHECK(count_suffix(&f, ".kvc") == 4);
    check_rule6(&f);
    check_index(&f);
    ds4_kvchunk_chain_free(cm);
    ds4_kvchunk_chain_free(cd);
    ds4_kvchunk_chain_free(cl);
    fx_done(&f);
}

/* A failed or short engine write leaves no file and commits nothing; the
 * next save covers the longer interval.  A failed head keeps its chunk. */
static void test_failed_write(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int t[80];
    seq(t, 80, 14);
    ds4_kvchunk_hash h20 = th(&f.root, t, 20), h40 = th(&h20, t + 20, 20);
    ds4_kvchunk_hash h60 = th(&h20, t + 20, 40), h80 = th(&h60, t + 60, 20);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 20);
    CHECK(save(&f, &s, ch, 20, CUT, true, NULL, at(0), &r));
    prefill(&s, t, 40);
    for (int mode = 1; mode <= 2; mode++) {
        s.fail_rows = mode;
        CHECK(!save(&f, &s, ch, 40, CUT, true, NULL, at(mode), &r));
        CHECK(err[0] != 0 && !r.chunk_written);
        CHECK(!on_disk(&f, &h40, false) && count_suffix(&f, ".tmp") == 0);
        CHECK(stats(&f).entries == 1 && ds4_kvchunk_chain_len(ch) == 1);
    }
    s.fail_rows = 0;
    prefill(&s, t, 60);
    CHECK(save(&f, &s, ch, 60, CUT, true, NULL, at(3), &r));
    CHECK(r.kind == NEW && r.start == 20 && r.end == 60 && on_disk(&f, &h60, false));
    s.fail_head = true;
    prefill(&s, t, 80);
    CHECK(save(&f, &s, ch, 80, EVICT, true, NULL, at(4), &r));
    CHECK(r.chunk_written && !r.head_written);
    CHECK(on_disk(&f, &h80, false) && !on_disk(&f, &h80, true));
    CHECK(count_suffix(&f, ".tmp") == 0 && count_suffix(&f, ".kvh") == 0);
    check_index(&f);
    check_rule6(&f);
    ds4_kvchunk_chain_free(ch);
    fx_done(&f);
}

/* An engine failure during a load fails it and deletes no file: the files
 * passed the store's checks.  The next load succeeds. */
static void test_engine_failure(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int t[20];
    seq(t, 20, 15);
    ds4_kvchunk_hash h20 = th(&f.root, t, 20);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 20);
    CHECK(save(&f, &s, ch, 20, EVICT, true, NULL, at(0), &r) && r.head_written);
    fake s2 = {0};
    s2.fail_load_rows = true;
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_load_result lr;
    CHECK(load(&f, &s2, ch2, t, 20, at(1), &lr) == FAILED);
    CHECK(!s2.valid && s2.begins == 1 && lr.files_dropped == 0 && lr.tokens == NULL);
    CHECK(strstr(err, "injected") != NULL && ds4_kvchunk_chain_len(ch2) == 0);
    CHECK(on_disk(&f, &h20, false) && on_disk(&f, &h20, true));
    ds4_kvchunk_store_load_result_free(&lr);
    s2.fail_load_rows = false;
    CHECK(load(&f, &s2, ch2, t, 20, at(2), &lr) == HIT && s2.valid && s2.pos == 20);
    ds4_kvchunk_store_load_result_free(&lr);
    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_chain_free(ch2);
    fx_done(&f);
}

/* Open deletes the store's temp files and no other name: old .kv files,
 * their temps and other files survive opens, saves and reclaims. */
static void test_temps_and_old(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    ds4_kvchunk_hash h = hval(0x33);
    char hex[80], name[120];
    name_of(&h, false, hex);
    hex[64] = 0;
    const char *keep[] = {".kv", ".kv.tmp.1234", ".kvc.old", ""};
    const char *drop[] = {".kvc.tmp", ".kvh.tmp"};
    for (size_t i = 0; i < 4; i++) {
        snprintf(name, sizeof(name), "%s%s", hex, keep[i]);
        write_file(&f, name, "old store bytes", 15, clock_at(-60));
    }
    write_file(&f, "README", "x", 1, clock_at(-60));
    /* Upper-case hex is not a name the store writes. */
    snprintf(name, sizeof(name), "%.64s.kvc",
             "ABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABAB");
    write_file(&f, name, "DSKC", 4, clock_at(-60));
    for (size_t i = 0; i < 2; i++) {
        snprintf(name, sizeof(name), "%s%s", hex, drop[i]);
        write_file(&f, name, "partial", 7, clock_at(-60));
    }
    fx_open(&f);
    struct stat sb;
    for (size_t i = 0; i < 4; i++) {
        snprintf(name, sizeof(name), "%s%s", hex, keep[i]);
        CHECK(stat_name(&f, name, &sb) && sb.st_size == 15);
    }
    for (size_t i = 0; i < 2; i++) {
        snprintf(name, sizeof(name), "%s%s", hex, drop[i]);
        CHECK(!stat_name(&f, name, &sb));
    }
    CHECK(stat_name(&f, "README", &sb));
    snprintf(name, sizeof(name), "%.64s.kvc",
             "ABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABAB");
    CHECK(stat_name(&f, name, &sb));
    CHECK(stats(&f).entries == 0 && stats(&f).chunk_bytes == 0);
    fx_close(&f);

    /* A budget too small for any chunk: the save fails and the reclaim
     * leaves every other file alone. */
    f.chunk_budget = CHUNK20 - 1;
    fx_open(&f);
    int t[20];
    seq(t, 20, 16);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 20);
    CHECK(!save(&f, &s, ch, 20, CUT, true, NULL, at(0), &r));
    for (size_t i = 0; i < 4; i++) {
        snprintf(name, sizeof(name), "%s%s", hex, keep[i]);
        CHECK(stat_name(&f, name, &sb) && sb.st_size == 15 && sb.st_mtim.tv_sec == clock_at(-60));
    }
    CHECK(count_suffix(&f, ".kvc") == 1);
    ds4_kvchunk_chain_free(ch);
    fx_done(&f);
}

/* ======================================================================
 * Randomized model test of the file layer.
 *
 * A seeded world of three sessions runs random saves, loads, rewinds,
 * reopens, clock steps, engine failures and outside faults (deleted, cut,
 * lengthened and version-flipped files) against small budgets.  After each
 * step an oracle reads the directory with its own parser of the documented
 * file layout (the header comment of ds4_kvchunk_store.h), and checks the
 * guarantees S1-S8 and rules 1-8 against the disk, never against the
 * store's own index, except where it compares the two.
 *
 * Reproduce a failure: KVCHUNK_MODEL_SEED=<n> [KVCHUNK_MODEL_STEPS=<n>].
 * ====================================================================== */

/* Files the store must never touch: not its names (S1, S7). */
#define H33 "3333333333333333333333333333333333333333333333333333333333333333"
static const char *const KEEPERS[] = {
    "README", H33 ".kv", H33 ".kv.tmp.1234", H33 ".kvc.old",
    "ABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABAB.kvc"};

typedef struct { uint64_t s; } rng_t;

static uint64_t rn64(rng_t *r) {
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static uint32_t rn(rng_t *r, uint32_t n) {
    return (uint32_t)((rn64(r) >> 11) % n);
}

static bool pct(rng_t *r, unsigned p) {
    return rn(r, 100) < p;
}

/* The oracle counts violations and names the line; a model test run fails
 * when the count is not zero.  The oracle's own test runs it quiet. */
static int viol, viol_base;
static bool viol_quiet;
static unsigned long cur_seed;
static int cur_step;
static bool cur_dirty;      /* an outside fault is pending, for the message */
#define V(cond) do { \
    if (!(cond)) { \
        viol++; \
        if (!viol_quiet && viol - viol_base <= 12) { \
            fprintf(stderr, "VIOLATION seed=%lu step=%d%s line %d: %s\n", \
                    cur_seed, cur_step, cur_dirty ? " (outside fault pending)" : "", \
                    __LINE__, #cond); \
        } \
    } \
} while (0)

/* ---- the oracle's reading of the directory ---- */

typedef enum { K_VALID, K_FOREIGN, K_BAD } ofile_kind;

typedef struct {
    char name[80];
    bool head;
    ds4_kvchunk_hash h;
    uint64_t size;
    long long mtime;
    ofile_kind kind;
    /* chunk */
    uint32_t start, end;
    ds4_kvchunk_hash parent;
    bool keyed;
    uint64_t tlen, rows, tool;
    uint8_t thash[32];
    bool fmt_ok;      /* flags, cursors and zero fields as documented */
    bool hash_ok;     /* SHA-256(parent, ids) is the name */
    bool rows_ok;     /* the rows blob is the fake's rows of these ids */
    int *ids;
    uint8_t *tool_map;
    /* head */
    uint32_t hcursor, hpos;
    uint64_t hdig, hbytes;
} ofile;

typedef struct {
    ofile *f;
    size_t n, cap;
    char tmp[16][80];
    size_t n_tmp;
    size_t n_other;       /* files that are not the store's */
} odir;

static uint8_t *slurp(const char *path, size_t *n) {
    FILE *fp = fopen(path, "rb");
    struct stat sb;
    *n = 0;
    if (!fp) return NULL;
    if (fstat(fileno(fp), &sb) != 0) {
        fclose(fp);
        return NULL;
    }
    uint8_t *b = malloc((size_t)sb.st_size + 1);
    *n = fread(b, 1, (size_t)sb.st_size, fp);
    fclose(fp);
    return b;
}

/* 0: not a store name; 1: chunk or head; 2: temp. */
static int o_classify(const char *nm, ds4_kvchunk_hash *h, bool *head) {
    size_t l = strlen(nm);
    if (l != 68 && l != 72) return 0;
    for (int i = 0; i < 64; i++) {
        char c = nm[i];
        int v = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (v < 0) return 0;
        if (i % 2 == 0) h->b[i / 2] = (uint8_t)(v << 4);
        else h->b[i / 2] |= (uint8_t)v;
    }
    if (!strncmp(nm + 64, ".kvc", 5)) { *head = false; return 1; }
    if (!strncmp(nm + 64, ".kvh", 5)) { *head = true; return 1; }
    if (!strcmp(nm + 64, ".kvc.tmp") || !strcmp(nm + 64, ".kvh.tmp")) return 2;
    return 0;
}

static void o_parse_chunk(ofile *o, const uint8_t *b, size_t n) {
    o->kind = K_BAD;
    if (n < 5 || memcmp(b, "DSKC", 4)) return;
    if (b[4] != 1) {
        o->kind = K_FOREIGN;
        return;
    }
    if (n < 136) return;
    o->start = get32(b + 8);
    o->end = get32(b + 12);
    if (o->end <= o->start) return;
    memcpy(o->parent.b, b + 48, 32);
    o->keyed = b[5] & 1;
    o->tlen = get64(b + 80);
    memcpy(o->thash, b + 88, 32);
    o->rows = get64(b + 120);
    o->tool = get64(b + 128);
    if (o->rows > n || o->tool > n) return;
    if (136 + 4ull * (o->end - o->start) + o->rows + o->tool != n) return;
    if (!o->keyed && (o->tlen || o->tool || !zero(b + 88, 32))) return;
    o->kind = K_VALID;
    o->fmt_ok = !(b[5] & ~1) && !b[6] && !b[7] && get32(b + 16) == o->start &&
                zero(b + 20, 12) && get32(b + 32) == o->end && zero(b + 36, 12);
    uint32_t cnt = o->end - o->start;
    o->ids = malloc(cnt * sizeof(int));
    for (uint32_t i = 0; i < cnt; i++) o->ids[i] = (int)get32(b + 136 + 4 * i);
    o->hash_ok = !memcmp(th(&o->parent, o->ids, cnt).b, o->h.b, 32);
    const uint8_t *rb = b + 136 + 4 * cnt;
    o->rows_ok = o->rows == ROWS_HDR + (uint64_t)ROW * cnt && get32(rb) == o->start &&
                 get32(rb + 4) == o->end;
    for (uint32_t i = 0; o->rows_ok && i < cnt; i++) {
        uint8_t want[ROW];
        row_encode(want, o->start + i, o->ids[i]);
        o->rows_ok = !memcmp(rb + ROWS_HDR + ROW * i, want, ROW);
    }
    if (o->tool) {
        o->tool_map = malloc(o->tool);
        memcpy(o->tool_map, b + n - o->tool, o->tool);
    }
}

static void o_parse_head(ofile *o, const uint8_t *b, size_t n) {
    o->kind = K_BAD;
    if (n < 5 || memcmp(b, "DSKH", 4)) return;
    if (b[4] != 1) {
        o->kind = K_FOREIGN;
        return;
    }
    if (n < 32 || !zero(b + 5, 3)) return;
    o->hbytes = get64(b + 24);
    if (o->hbytes > n || 32 + o->hbytes != n) return;
    o->kind = K_VALID;
    o->fmt_ok = zero(b + 12, 12);
    o->hcursor = get32(b + 8);
    if (o->hbytes == HEAD) {
        o->hpos = get32(b + 32);
        o->hdig = get64(b + 36);
    }
}

static void odir_read(const fixture *f, odir *d) {
    memset(d, 0, sizeof(*d));
    DIR *dir = opendir(f->dir);
    struct dirent *de;
    while (dir && (de = readdir(dir)) != NULL) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        ds4_kvchunk_hash h;
        bool head = false;
        int c = o_classify(de->d_name, &h, &head);
        if (c == 0) {
            d->n_other++;
            continue;
        }
        if (c == 2) {
            if (d->n_tmp < 16) snprintf(d->tmp[d->n_tmp], 80, "%s", de->d_name);
            d->n_tmp++;
            continue;
        }
        if (d->n == d->cap) {
            d->cap = d->cap ? 2 * d->cap : 32;
            d->f = realloc(d->f, d->cap * sizeof(*d->f));
        }
        ofile *o = &d->f[d->n++];
        memset(o, 0, sizeof(*o));
        snprintf(o->name, sizeof(o->name), "%s", de->d_name);
        o->head = head;
        o->h = h;
        char p[700];
        struct stat sb;
        path_of(f, de->d_name, p);
        if (stat(p, &sb) != 0) {
            d->n--;
            continue;
        }
        o->size = (uint64_t)sb.st_size;
        o->mtime = (long long)sb.st_mtim.tv_sec;
        size_t n;
        uint8_t *b = slurp(p, &n);
        if (head) o_parse_head(o, b, n);
        else o_parse_chunk(o, b, n);
        free(b);
    }
    if (dir) closedir(dir);
}

static void odir_free(odir *d) {
    for (size_t i = 0; i < d->n; i++) {
        free(d->f[i].ids);
        free(d->f[i].tool_map);
    }
    free(d->f);
    memset(d, 0, sizeof(*d));
}

static ofile *o_find(const odir *d, const ds4_kvchunk_hash *h, bool head) {
    for (size_t i = 0; i < d->n; i++) {
        if (d->f[i].head == head && !memcmp(d->f[i].h.b, h->b, 32)) return &d->f[i];
    }
    return NULL;
}

/* A chunk the model counts as readable: documented layout, size, and its
 * ids give its name. */
static bool o_usable(const ofile *o) {
    return o && !o->head && o->kind == K_VALID && o->hash_ok;
}

/* The head of chunk c, when the layout is valid and its cursor is the
 * chunk's end. */
static const ofile *o_head_of(const odir *d, const ofile *c) {
    const ofile *h = o_find(d, &c->h, true);
    return h && h->kind == K_VALID && h->hcursor == c->end ? h : NULL;
}

/* The complete chain of chunk c, root first; false when it is broken. */
static bool o_path(const odir *d, const ofile *c, const ofile **path, size_t *n_out,
                   const ds4_kvchunk_hash *root) {
    size_t n = 0;
    const ofile *cur = c;
    const ofile *rev[200];
    for (;;) {
        if (!o_usable(cur) || n >= 200) return false;
        if (n && rev[n - 1]->start != cur->end) return false;
        rev[n++] = cur;
        if (cur->start == 0) {
            if (memcmp(cur->parent.b, root->b, 32)) return false;
            break;
        }
        cur = o_find(d, &cur->parent, false);
        if (!cur) return false;
    }
    for (size_t i = 0; i < n; i++) path[i] = rev[n - 1 - i];
    *n_out = n;
    return true;
}

static bool o_text_matches(const ofile *m, const char *q, size_t qn) {
    if (!m->keyed || m->tlen > qn) return false;
    ds4_sha256 c;
    uint8_t dg[32];
    ds4_sha256_init(&c);
    ds4_sha256_update(&c, q, (size_t)m->tlen);
    ds4_sha256_final(&c, dg);
    return !memcmp(dg, m->thash, 32);
}

typedef struct {
    const ofile *leaf;
    uint32_t head_end, match_end;
    const ofile *path[200];
    size_t np;
} ocand;

/* Every resume the disk offers for the request, and the best by the header
 * of ds4_kvchunk_lookup: the largest head end, then the longest match.  The
 * match is the request text it covers: two chains that cover the same text
 * and differ in hidden tokens tie, and the design leaves the tie open.  n_equal counts candidates
 * with the best's text key and another leaf (rule 5). */
static bool o_best(const odir *d, const ds4_kvchunk_hash *root, const char *q, size_t qn,
                   ocand *best, size_t *n_cand, size_t *n_equal) {
    bool have = false;
    *n_cand = 0;
    *n_equal = 0;
    for (size_t i = 0; i < d->n; i++) {
        const ofile *m = &d->f[i];
        ocand c;
        if (!o_usable(m) || !o_text_matches(m, q, qn)) continue;
        if (!o_path(d, m, c.path, &c.np, root)) continue;
        c.leaf = m;
        c.match_end = m->end;
        c.head_end = 0;
        for (size_t j = c.np; j > 0; j--) {
            if (o_head_of(d, c.path[j - 1])) {
                c.head_end = c.path[j - 1]->end;
                break;
            }
        }
        (*n_cand)++;
        if (!have || c.head_end > best->head_end ||
            (c.head_end == best->head_end && m->tlen > best->leaf->tlen)) {
            *best = c;
            have = true;
        }
    }
    if (have) {
        for (size_t i = 0; i < d->n; i++) {
            const ofile *m = &d->f[i];
            if (m != best->leaf && o_usable(m) && o_text_matches(m, q, qn) &&
                m->tlen == best->leaf->tlen && !memcmp(m->thash, best->leaf->thash, 32)) {
                (*n_equal)++;
            }
        }
    }
    return have;
}

/* ---- the world ---- */

#define NS 3          /* sessions */
#define NH 6          /* remembered token lists, for requests */
#define LIMIT 150     /* tokens in a session */
#define MAXCP 200

typedef struct {
    ds4_kvchunk_hash h;
    uint32_t end;
} cpref;

typedef struct {
    cpref c[MAXCP];
    size_t n;
    int ids[MAXT];
    uint32_t n_ids;
} chain_snap;

typedef struct {
    fake f;
    ds4_kvchunk_chain *ch;
    uint32_t n;                 /* the token list is f.tok[0, n) */
} sess;

typedef struct {
    unsigned save_new, save_same, save_exists, save_refused, save_engine_fail, save_no_room;
    unsigned save_rewound, save_head, save_head_lost, save_head_only_victim;
    unsigned victims_chunk, victims_multi_live, save_text_empty, save_tool;
    unsigned load_hit_full, load_hit_replay, load_hit_nohead, load_miss, load_failed;
    unsigned load_dropped, load_rule5, load_tool;
    unsigned reopen, reopen_faulted, reopen_dropped, mid_faults, clock_back, clock_back_reclaim;
    unsigned steps;
} cover;

typedef struct {
    rng_t r;
    unsigned long seed;
    fixture fx;
    sess s[NS];
    struct { int tok[MAXT]; uint32_t n; } hist[NH];
    size_t n_hist;
    int minute, max_minute;
    bool dirty;                 /* an outside fault since the last open */
    bool over;                  /* a budget was cut below what the disk holds */
    bool faults;                /* this seed injects outside faults */
    char faulted[1024][80];
    size_t n_faulted;
    cover cv;
} world;

static bool is_faulted(const world *w, const char *name) {
    for (size_t i = 0; i < w->n_faulted; i++) {
        if (!strcmp(w->faulted[i], name)) return true;
    }
    return false;
}

/* A file of the same hash as a faulted one: a load drops a chunk's head
 * with the chunk. */
static bool hash_faulted(const world *w, const char *name) {
    for (size_t i = 0; i < w->n_faulted; i++) {
        if (!strncmp(w->faulted[i], name, 64)) return true;
    }
    return false;
}

static void note_faulted(world *w, const char *name) {
    if (is_faulted(w, name) || w->n_faulted == 1024) return;
    snprintf(w->faulted[w->n_faulted++], 80, "%s", name);
}

/* What a token renders to: ids 2k and 2k+1 render alike, multiples of four
 * render nothing (hidden reasoning), and ids from 1000 are unique. */
static size_t render_tok(int id, char *o) {
    if (id >= 1000) return (size_t)sprintf(o, "u%d,", id);
    if (id % 4 == 0) return 0;
    return (size_t)sprintf(o, "%d,", id >> 1);
}

static void vtext(const int *t, uint32_t n, const char *tail, text_buf *out) {
    out->n = 0;
    for (uint32_t i = 0; i < n; i++) out->n += render_tok(t[i], out->b + out->n);
    out->n += (size_t)snprintf(out->b + out->n, sizeof(out->b) - out->n, "%s", tail);
}

static int draw_tok(rng_t *r) {
    return pct(r, 60) ? (int)rn(r, 12) : 1000 + (int)rn(r, 60000);
}

static uint64_t clock_min(const world *w) {
    return T0 + 60ull * (uint64_t)w->minute;
}

static uint64_t world_now(world *w) {
    return clock_min(w) + rn(&w->r, 60);
}

static void snap_chain(const ds4_kvchunk_chain *ch, chain_snap *o) {
    o->n = ds4_kvchunk_chain_len(ch);
    for (size_t i = 0; i < o->n; i++) {
        ds4_kvchunk_checkpoint cp = ds4_kvchunk_chain_at(ch, i);
        o->c[i].h = cp.hash;
        o->c[i].end = cp.end;
    }
    const int *ids = ds4_kvchunk_chain_ids(ch, &o->n_ids);
    if (o->n_ids) memcpy(o->ids, ids, o->n_ids * sizeof(int));
}

static bool chain_snap_eq(const chain_snap *a, const chain_snap *b) {
    if (a->n != b->n || a->n_ids != b->n_ids) return false;
    for (size_t i = 0; i < a->n; i++) {
        if (a->c[i].end != b->c[i].end || memcmp(a->c[i].h.b, b->c[i].h.b, 32)) return false;
    }
    return !a->n_ids || !memcmp(a->ids, b->ids, a->n_ids * sizeof(int));
}

/* The file of a live chain's checkpoint is there and whole, unless an outside
 * fault cut or removed that very file while the store was open (the store
 * cannot see that until it reopens). */
static bool chain_file_ok(const world *w, const odir *d, const ds4_kvchunk_hash *h) {
    char name[80];
    name_of(h, false, name);
    return o_usable(o_find(d, h, false)) || (w->dirty && is_faulted(w, name));
}

static bool in_any_chain(const world *w, const ds4_kvchunk_hash *h) {
    for (int i = 0; i < NS; i++) {
        for (size_t j = 0; j < ds4_kvchunk_chain_len(w->s[i].ch); j++) {
            if (!memcmp(ds4_kvchunk_chain_at(w->s[i].ch, j).hash.b, h->b, 32)) return true;
        }
    }
    return false;
}

/* Every file of the directory is the same as before, or gone, never new or
 * changed in size; with same_mtime, never touched either. */
static bool dir_only_shrank(const odir *before, const odir *after, bool same_mtime) {
    for (size_t i = 0; i < after->n; i++) {
        const ofile *a = &after->f[i], *b = NULL;
        for (size_t j = 0; j < before->n; j++) {
            if (!strcmp(before->f[j].name, a->name)) b = &before->f[j];
        }
        if (!b || b->size != a->size || (same_mtime && b->mtime != a->mtime)) return false;
    }
    return true;
}

static bool dir_equal(const odir *a, const odir *b) {
    return a->n == b->n && dir_only_shrank(a, b, true);
}

/* ---- the oracle: facts that hold after every step ---- */

static void oracle_dir(world *w, const odir *d, bool just_opened) {
    const ds4_kvchunk_hash *root = &w->fx.root;
    uint64_t chunk_sum = 0, head_sum = 0;
    for (size_t i = 0; i < d->n; i++) {
        const ofile *o = &d->f[i];
        bool faulted = is_faulted(w, o->name);
        if (!o->head) chunk_sum += o->size;
        else head_sum += o->size;
        V(o->mtime % 60 == 0);                         /* S4: every clock is a whole minute */
        if (!faulted) {
            V(o->kind == K_VALID);                     /* S3: only whole files */
            if (o->kind == K_VALID && !o->head) {
                V(o->fmt_ok && o->hash_ok && o->rows_ok);   /* rule 1, layout */
            }
            if (o->kind == K_VALID && o->head) V(o->fmt_ok && o->hbytes == HEAD);
        }
        if (just_opened) {
            V(o->kind != K_BAD);                       /* S1 */
        }
        if (o->head) {
            const ofile *c = o_find(d, &o->h, false);
            if (just_opened) V(c && c->kind != K_BAD);   /* S1: no orphan head */
            if (!w->dirty) V(c != NULL);
            if (c && o->kind == K_VALID && c->kind == K_VALID && o_usable(c)) {
                if (just_opened) V(o->hcursor == c->end);
                /* The head belongs to the token ids of its chain. */
                const ofile *path[200];
                size_t np;
                if (!faulted && o->hcursor == c->end && o_path(d, c, path, &np, root)) {
                    int ids[MAXT];
                    uint32_t n = 0;
                    for (size_t j = 0; j < np; j++) {
                        memcpy(ids + n, path[j]->ids, (path[j]->end - path[j]->start) * sizeof(int));
                        n += path[j]->end - path[j]->start;
                    }
                    V(o->hpos == c->end && o->hdig == tokens_digest(ids, n));
                }
            }
            continue;
        }
        /* Rule 6 on disk, read from the files. */
        if (o->kind == K_VALID && o->start > 0) {
            const ofile *p = o_find(d, &o->parent, false);
            if (p && p->kind == K_VALID && p->end == o->start) V(p->mtime >= o->mtime);
        }
    }
    for (size_t i = 0; i < d->n_tmp && i < 16; i++) V(is_faulted(w, d->tmp[i]));   /* S3 */
    V(d->n_tmp <= 16);
    /* Files that are not the store's survive everything, unchanged (S1, S7). */
    V(d->n_other == sizeof(KEEPERS) / sizeof(KEEPERS[0]));
    for (size_t i = 0; i < sizeof(KEEPERS) / sizeof(KEEPERS[0]); i++) {
        struct stat sb;
        V(stat_name(&w->fx, KEEPERS[i], &sb) && sb.st_size == 15 &&
          sb.st_mtim.tv_sec == clock_at(-60));
    }
    V(chunk_sum <= UINT64_MAX && head_sum <= UINT64_MAX);

    /* The index and the disk agree, when nothing outside changed the disk. */
    const ds4_kvchunk *kc = ds4_kvchunk_store_index(w->fx.st);
    char e[256];
    V(ds4_kvchunk_check(kc, e, sizeof(e)));
    if (!w->dirty) {
        size_t nch = 0, nh = 0, nfor = 0;
        uint64_t cb = 0, hb = 0;
        for (size_t i = 0; i < d->n; i++) {
            const ofile *o = &d->f[i];
            if (o->kind == K_BAD) continue;
            ds4_kvchunk_entry en;
            if (!o->head) {
                nch++;
                cb += o->size;
                nfor += o->kind == K_FOREIGN;
                V(ds4_kvchunk_get(kc, &o->h, &en));
                if (!ds4_kvchunk_get(kc, &o->h, &en)) continue;
                V(en.chunk.bytes == o->size && (long long)en.chunk.last_use == o->mtime);
                V(en.chunk.foreign == (o->kind == K_FOREIGN));
                if (o->kind == K_VALID) {
                    V(en.chunk.start == o->start && en.chunk.end == o->end);
                    V(!memcmp(en.chunk.parent.b, o->parent.b, 32));
                    V(en.chunk.has_text_key == o->keyed && en.chunk.text_len == o->tlen);
                }
            } else {
                const ofile *c = o_find(d, &o->h, false);
                if (!c || c->kind == K_BAD) continue;
                nh++;
                hb += o->size;
                V(ds4_kvchunk_get(kc, &o->h, &en));
                if (!ds4_kvchunk_get(kc, &o->h, &en)) continue;
                V(en.head.present && en.head.bytes == o->size &&
                  (long long)en.head.last_use == o->mtime);
            }
        }
        ds4_kvchunk_stats st;
        ds4_kvchunk_stats_get(kc, &st);
        V(st.entries == nch && st.heads == nh && st.foreign == nfor);
        V(st.chunk_bytes == cb && st.head_bytes == hb);
    }

    /* Every live chain is complete in the index (S6) and is the hash of its
     * ids, recomputed here from the documented rule. */
    for (int i = 0; i < NS; i++) {
        const ds4_kvchunk_chain *ch = w->s[i].ch;
        if (!w->dirty) V(ds4_kvchunk_chain_check(kc, ch, e, sizeof(e)));
        uint32_t n;
        const int *ids = ds4_kvchunk_chain_ids(ch, &n);
        ds4_kvchunk_hash prev = *root;
        uint32_t at_end = 0;
        for (size_t j = 0; j < ds4_kvchunk_chain_len(ch); j++) {
            ds4_kvchunk_checkpoint cp = ds4_kvchunk_chain_at(ch, j);
            V(cp.end > at_end && cp.end <= n);
            if (cp.end <= at_end || cp.end > n) break;
            ds4_kvchunk_hash h = th(&prev, ids + at_end, cp.end - at_end);
            V(!memcmp(h.b, cp.hash.b, 32));
            V(chain_file_ok(w, d, &cp.hash));              /* its file is there */
            prev = h;
            at_end = cp.end;
        }
        V(at_end == n);
    }
    V(w->fx.rule6_warnings == 0);                      /* rule 6 held at every reclaim */
}

/* ---- outside faults: the durability table ---- */

static void cp_file(const fixture *f, const char *from, const char *to) {
    char a[700], b[700];
    path_of(f, from, a);
    path_of(f, to, b);
    size_t n;
    uint8_t *buf = slurp(a, &n);
    write_file(f, to, buf, n, clock_at(-60));
    free(buf);
    (void)b;
}

static void set_mtime(const char *p, const struct timespec *mt) {
    struct timespec ts[2] = {*mt, *mt};
    utimensat(AT_FDCWD, p, ts, 0);
}

/* One fault on a random store file: deleted, cut at a random byte, longer,
 * or of another version.  With only_dead, never a file of a live chain.
 * Returns false when no file qualifies. */
static bool fault_one(world *w, bool only_dead, unsigned long salt) {
    odir d;
    odir_read(&w->fx, &d);
    size_t cand[256], nc = 0;
    for (size_t i = 0; i < d.n && nc < 256; i++) {
        if (only_dead && in_any_chain(w, &d.f[i].h)) continue;
        cand[nc++] = i;
    }
    bool did = false;
    if (nc) {
        const ofile *o = &d.f[cand[rn(&w->r, (uint32_t)nc)]];
        char p[700];
        struct stat sb;
        path_of(&w->fx, o->name, p);
        if (stat(p, &sb) == 0) {
            note_faulted(w, o->name);
            did = true;
            switch (rn(&w->r, 5 + (salt & 0))) {
            case 0:
            case 1:
                unlink(p);
                break;
            case 2:
            case 3: {
                off_t cut = sb.st_size ? (off_t)rn(&w->r, (uint32_t)sb.st_size) : 0;
                if (truncate(p, cut) == 0) set_mtime(p, &sb.st_mtim);
                break;
            }
            default: {
                if (rn(&w->r, 2)) {
                    FILE *fp = fopen(p, "ab");
                    if (fp) {
                        fputs("junk", fp);
                        fclose(fp);
                        set_mtime(p, &sb.st_mtim);
                    }
                } else {
                    FILE *fp = fopen(p, "r+b");   /* another version byte */
                    if (fp && fseek(fp, 4, SEEK_SET) == 0) fputc(2, fp);
                    if (fp) fclose(fp);
                    set_mtime(p, &sb.st_mtim);
                }
                break;
            }
            }
        }
    }
    odir_free(&d);
    return did;
}

/* Files only a closed store meets: junk with a store name, an orphan head,
 * a leftover temp file, a head of another position under a chunk's name. */
static void fault_junk(world *w) {
    ds4_kvchunk_hash h = hval((uint8_t)(0xc0 + rn(&w->r, 8)));
    char name[80];
    uint8_t buf[300];
    for (size_t i = 0; i < sizeof(buf); i++) buf[i] = (uint8_t)rn(&w->r, 256);
    switch (rn(&w->r, 4)) {
    case 0:
        name_of(&h, false, name);
        write_file(&w->fx, name, buf, rn(&w->r, 300), clock_at(-60));
        break;
    case 1:
        name_of(&h, true, name);
        memcpy(buf, "DSKH", 4);
        buf[4] = 1;
        memset(buf + 5, 0, 27);
        put64(buf + 24, 8);
        write_file(&w->fx, name, buf, 40, clock_at(-60));
        break;
    case 2:
        name_of(&h, false, name);
        strcat(name, ".tmp");
        write_file(&w->fx, name, buf, rn(&w->r, 100), clock_at(-60));
        break;
    default: {
        /* A head file copied under the name of a chunk that ends elsewhere:
         * its cursor is not that chunk's end. */
        odir d;
        odir_read(&w->fx, &d);
        const ofile *src = NULL, *dst = NULL;
        for (size_t i = 0; i < d.n; i++) {
            if (d.f[i].head && d.f[i].kind == K_VALID) src = &d.f[i];
        }
        for (size_t i = 0; src && i < d.n; i++) {
            if (!d.f[i].head && d.f[i].kind == K_VALID && d.f[i].end != src->hcursor &&
                !o_find(&d, &d.f[i].h, true)) {
                dst = &d.f[i];
            }
        }
        if (src && dst) {
            char to[80];
            name_of(&dst->h, true, to);
            cp_file(&w->fx, src->name, to);
            note_faulted(w, to);
        }
        odir_free(&d);
        return;
    }
    }
    note_faulted(w, name);
}

/* ---- operations ---- */

static void s_set(sess *s, const int *t, uint32_t n) {
    if (n) {
        prefill(&s->f, t, n);
    } else {
        s->f.pos = 0;
        s->f.valid = false;
    }
    s->n = n;
}

static void op_grow(world *w) {
    sess *s = &w->s[rn(&w->r, NS)];
    uint32_t k = 1 + rn(&w->r, 25);
    if (s->n + k > LIMIT) return;
    int t[MAXT];
    memcpy(t, s->f.tok, s->n * sizeof(int));
    for (uint32_t i = 0; i < k; i++) t[s->n + i] = draw_tok(&w->r);
    s_set(s, t, s->n + k);
}

static void op_rewind(world *w) {
    sess *s = &w->s[rn(&w->r, NS)];
    if (!s->n) return;
    uint32_t keep = rn(&w->r, s->n + 1);
    uint32_t k = rn(&w->r, 12);
    int t[MAXT];
    memcpy(t, s->f.tok, keep * sizeof(int));
    for (uint32_t i = 0; i < k; i++) t[keep + i] = draw_tok(&w->r);
    s_set(s, t, keep + k);
}

static void op_adopt(world *w) {
    sess *s = &w->s[rn(&w->r, NS)];
    int t[MAXT];
    uint32_t n;
    if (w->n_hist && pct(&w->r, 70)) {
        size_t h = rn(&w->r, (uint32_t)w->n_hist);
        n = rn(&w->r, w->hist[h].n + 1);
        memcpy(t, w->hist[h].tok, n * sizeof(int));
    } else {
        sess *o = &w->s[rn(&w->r, NS)];
        n = rn(&w->r, o->n + 1);
        memcpy(t, o->f.tok, n * sizeof(int));
    }
    uint32_t k = rn(&w->r, 8);
    for (uint32_t i = 0; i < k; i++) t[n + i] = draw_tok(&w->r);
    s_set(s, t, n + k);
}

static void remember(world *w) {
    sess *s = &w->s[rn(&w->r, NS)];
    if (!s->n) return;
    size_t slot = w->n_hist < NH ? w->n_hist++ : rn(&w->r, NH);
    memcpy(w->hist[slot].tok, s->f.tok, s->n * sizeof(int));
    w->hist[slot].n = s->n;
}

static void set_live(world *w) {
    for (int i = 0; i < NS; i++) w->fx.live[i] = w->s[i].ch;
    w->fx.n_live = NS;
}

static uint64_t sum_chunks(const odir *d) {
    uint64_t t = 0;
    for (size_t i = 0; i < d->n; i++) {
        if (!d->f[i].head && d->f[i].kind != K_BAD) t += d->f[i].size;
    }
    return t;
}

static uint64_t sum_heads(const odir *d) {
    uint64_t t = 0;
    for (size_t i = 0; i < d->n; i++) {
        if (d->f[i].head && d->f[i].kind != K_BAD) t += d->f[i].size;
    }
    return t;
}

static bool in_dir(const odir *d, const char *name) {
    for (size_t i = 0; i < d->n; i++) {
        if (!strcmp(d->f[i].name, name)) return true;
    }
    return false;
}

typedef struct {
    size_t chunks;       /* chunk files that left, each with its head */
    size_t heads;        /* heads that left while their chunk stayed */
} lost;

/* Reclaim, read from the disk: what left, against the order, the protection
 * and the stop rule that the header of plan_reclaim states. */
static lost check_reclaim(world *w, const odir *d0, const odir *d1, uint64_t incoming,
                          const ds4_kvchunk_hash *prot, size_t n_prot) {
    lost l = {0, 0};
    uint64_t gone_bytes = 0;
    const ofile *last = NULL;   /* the youngest victim in the reclaim order */
    for (size_t i = 0; i < d0->n; i++) {
        const ofile *o = &d0->f[i];
        if (o->kind == K_BAD || in_dir(d1, o->name)) continue;
        if (o->head) {
            const ofile *c = o_find(d0, &o->h, false);
            if (c && in_dir(d1, c->name)) l.heads++;
            continue;
        }
        l.chunks++;
        gone_bytes += o->size;
        for (size_t j = 0; j < n_prot; j++) V(memcmp(prot[j].b, o->h.b, 32));
        uint32_t oe = o->kind == K_VALID ? o->end : 0;
        uint32_t le = last && last->kind == K_VALID ? last->end : 0;
        if (!last || o->mtime > last->mtime || (o->mtime == last->mtime && oe < le)) last = o;
    }
    if (!last) return l;
    /* Victims that tie with the youngest on time and end leave in an order
     * the design does not state: the stop rule holds for the one that left
     * last, so for the largest of them at least. */
    uint64_t tie_max = 0;
    for (size_t i = 0; i < d0->n; i++) {
        const ofile *o = &d0->f[i];
        if (o->head || o->kind == K_BAD || in_dir(d1, o->name)) continue;
        uint32_t oe = o->kind == K_VALID ? o->end : 0;
        uint32_t le = last->kind == K_VALID ? last->end : 0;
        if (o->mtime == last->mtime && oe == le && o->size > tie_max) tie_max = o->size;
    }
    /* Oldest first, ties by the larger end: every victim sorts before every
     * surviving chunk that is not protected.  (With an outside fault pending
     * the index holds entries the disk no longer shows, so the order is not
     * visible on disk.) */
    for (size_t i = 0; i < d0->n && !w->dirty; i++) {
        const ofile *u = &d0->f[i];
        if (u->head || u->kind == K_BAD || !in_dir(d1, u->name)) continue;
        bool is_prot = false;
        for (size_t j = 0; j < n_prot; j++) is_prot |= !memcmp(prot[j].b, u->h.b, 32);
        if (is_prot) continue;
        for (size_t k = 0; k < d0->n; k++) {
            const ofile *v = &d0->f[k];
            if (v->head || v->kind == K_BAD || in_dir(d1, v->name)) continue;
            uint32_t ve = v->kind == K_VALID ? v->end : 0, ue = u->kind == K_VALID ? u->end : 0;
            V(v->mtime < u->mtime || (v->mtime == u->mtime && ve >= ue));   /* equal ends: free */
        }
    }
    /* It stops at the first victim that makes room, and it does make room. */
    if (!w->dirty) {
        uint64_t after = sum_chunks(d0) - gone_bytes;
        V(after + incoming <= w->fx.chunk_budget);
        V(after + tie_max + incoming > w->fx.chunk_budget);
    }
    return l;
}

static void op_save(world *w) {
    sess *s = &w->s[rn(&w->r, NS)];
    if (!s->n) return;
    fixture *fx = &w->fx;
    const uint32_t n = s->n;
    chain_snap b;
    snap_chain(s->ch, &b);
    chain_snap others[NS];
    for (int i = 0; i < NS; i++) snap_chain(w->s[i].ch, &others[i]);
    odir d0;
    odir_read(fx, &d0);

    /* What the chain keeps: its checkpoints at or below the common prefix. */
    uint32_t lcp = 0;
    while (lcp < b.n_ids && lcp < n && b.ids[lcp] == s->f.tok[lcp]) lcp++;
    size_t keep = 0;
    while (keep < b.n && b.c[keep].end <= lcp) keep++;
    uint32_t tip = keep ? b.c[keep - 1].end : 0;
    if (keep < b.n) w->cv.save_rewound++;

    /* End of the nearest head on the kept chain: a save 64 tokens past it is
     * exactly one head's worth of rows (T = 1024 / 16). */
    uint32_t kept_head = 0;
    if (keep) {
        const ofile *pc = o_find(&d0, &b.c[keep - 1].h, false);
        const ofile *pp[200];
        size_t npp;
        if (pc && o_path(&d0, pc, pp, &npp, &fx->root)) {
            for (size_t j = npp; j > 0; j--) {
                if (o_head_of(&d0, pp[j - 1])) {
                    kept_head = pp[j - 1]->end;
                    break;
                }
            }
        }
    }
    uint32_t edge = kept_head + HEAD / ROW - 1 + rn(&w->r, 3);
    uint32_t pos;
    unsigned k = rn(&w->r, 100);
    if (k < 14 && edge > tip && edge <= n) pos = edge;
    else if (k < 50 && tip < n) pos = tip + 1 + rn(&w->r, n - tip < 40 ? n - tip : 40);
    else if (k < 58 && tip > 0) pos = tip;
    else if (k < 66 && tip > 1) pos = 1 + rn(&w->r, tip - 1);
    else if (k < 74) pos = n;
    else if (k < 79) pos = 0;
    else if (k < 84) pos = n + 1 + rn(&w->r, 3);
    else pos = 1 + rn(&w->r, n);

    ds4_kvchunk_trigger trig = (ds4_kvchunk_trigger)rn(&w->r, 5);
    bool keyed = pct(&w->r, 75);
    char tool[32];
    size_t tool_len = 0;
    if (keyed && pct(&w->r, 40)) {
        tool_len = 1 + rn(&w->r, 24);
        for (size_t i = 0; i < tool_len; i++) tool[i] = (char)rn(&w->r, 256);
    }
    text_buf t;
    vtext(s->f.tok, pos <= n ? pos : n, pct(&w->r, 5) ? "!" : "", &t);

    int fail_rows = pct(&w->r, 6) ? 1 + (int)rn(&w->r, 2) : 0;
    bool fail_head = pct(&w->r, 6);
    uint32_t cur = n;
    if (pct(&w->r, 10)) cur = 1 + rn(&w->r, n);
    s->f.fail_rows = fail_rows;
    s->f.fail_head = fail_head;
    s->f.pos = cur;

    /* The expectation, from the documented rules and the disk. */
    ds4_kvchunk_hash parent = keep ? b.c[keep - 1].h : fx->root;
    bool refuse = pos == 0 || pos > n || pos < tip;
    ds4_kvchunk_hash target = parent;
    if (!refuse && pos > tip) target = th(&parent, s->f.tok + tip, pos - tip);
    const ofile *exist = refuse || pos == tip ? NULL : o_find(&d0, &target, false);
    bool is_exists = exist && o_usable(exist);
    ds4_kvchunk_save_kind want_kind = pos == tip ? SAME : (is_exists ? EXISTS : NEW);
    uint64_t declared = 136 + 4ull * (pos - tip) + ROWS_HDR + (uint64_t)ROW * (pos - tip) +
                        (keyed ? tool_len : 0);
    /* Protected: every live chain, and the chain of the target (I10). */
    ds4_kvchunk_hash prot[NS * MAXCP + MAXCP];
    size_t n_prot = 0;
    uint64_t prot_bytes = 0;
    for (int i = 0; i < NS; i++) {
        for (size_t j = 0; j < others[i].n; j++) {
            prot[n_prot++] = others[i].c[j].h;
            const ofile *o = o_find(&d0, &others[i].c[j].h, false);
            if (o) prot_bytes += o->size;
        }
    }
    if (is_exists) {
        const ofile *path[200];
        size_t np;
        if (o_path(&d0, exist, path, &np, &fx->root)) {
            for (size_t j = 0; j < np; j++) {
                if (!in_any_chain(w, &path[j]->h)) {
                    prot[n_prot++] = path[j]->h;
                    prot_bytes += path[j]->size;
                }
            }
        }
    }
    /* A foreign file under the planned name is the pending target for the
     * reclaim: kept, though the rename would replace it. */
    const ofile *foreign_at_target = refuse || pos == tip ? NULL : o_find(&d0, &target, false);
    if (foreign_at_target && !is_exists && foreign_at_target->kind == K_FOREIGN &&
        !in_any_chain(w, &target)) {
        prot[n_prot++] = target;
        prot_bytes += foreign_at_target->size;
    }
    uint64_t total0 = sum_chunks(&d0);
    bool engine_fault = want_kind == NEW && (cur < pos || fail_rows);
    bool fits = total0 + declared <= fx->chunk_budget || prot_bytes + declared <= fx->chunk_budget;

    set_live(w);
    ds4_kvchunk_store_save_args a;
    memset(&a, 0, sizeof(a));
    a.session = &s->f;
    a.chain = s->ch;
    a.tokens = s->f.tok;
    a.n_tokens = n;
    a.pos = pos;
    a.trigger = trig;
    if (keyed) {
        a.text = t.b;
        a.text_len = t.n;
        a.tool_map = tool_len ? tool : NULL;
        a.tool_map_len = tool_len;
    }
    a.live = fx->live;
    a.n_live = NS;
    a.now = world_now(w);
    const uint64_t clk = a.now - a.now % 60;
    ds4_kvchunk_store_save_result r;
    bool ok = ds4_kvchunk_store_save(fx->st, &a, &r, err, sizeof(err));
    s->f.fail_rows = 0;
    s->f.fail_head = false;
    s->f.pos = n;
    odir d1;
    odir_read(fx, &d1);

    if (refuse) {
        w->cv.save_refused++;
        V(!ok);
        V(dir_equal(&d0, &d1));                       /* nothing written, deleted, touched */
        V(!r.chunk_written && !r.head_written && r.files_deleted == 0);
    } else if (!ok) {
        V(!r.chunk_written);
        V(dir_only_shrank(&d0, &d1, false));          /* S3: a failure writes no file */
        V(d1.n_tmp == d0.n_tmp);
        lost l = check_reclaim(w, &d0, &d1, want_kind == NEW ? declared : 0, prot, n_prot);
        if (!w->dirty) {
            V(want_kind == NEW && (engine_fault || !fits));   /* only these may fail */
            if (engine_fault) {
                w->cv.save_engine_fail++;
            } else {
                w->cv.save_no_room++;
                V(strstr(err, "no room") != NULL);
                V(l.chunks == 0);               /* no chunk goes when none can make room */
            }
        }
    } else {
        if (!w->dirty) {
            V(!engine_fault);
            V(r.kind == want_kind);
        }
        if (!w->dirty) V(r.start == tip && r.end == pos);
        if (r.kind == NEW) w->cv.save_new++;
        if (r.kind == SAME) w->cv.save_same++;
        if (r.kind == EXISTS) w->cv.save_exists++;
        V(r.chunk_written == (r.kind == NEW));
        V((r.chunk_bytes_written > 0) == r.chunk_written);
        if (!w->dirty && r.kind == NEW) V(r.chunk_bytes_written == declared);
        V(r.head_bytes_written == (r.head_written ? 32 + HEAD : 0));
        if (keyed && r.kind == NEW && t.n == 0) w->cv.save_text_empty++;
        if (r.kind == NEW && tool_len) w->cv.save_tool++;
        lost l = check_reclaim(w, &d0, &d1, r.kind == NEW ? declared : 0, prot, n_prot);
        if (!w->dirty) V(r.files_deleted == l.chunks + l.heads);
        w->cv.save_head_only_victim += (unsigned)l.heads;
        if (l.chunks) {
            unsigned live = 0;
            for (int i = 0; i < NS; i++) live += others[i].n > 0;
            if (live >= 2) w->cv.victims_multi_live++;
            if (w->minute < w->max_minute) w->cv.clock_back_reclaim++;
            w->cv.victims_chunk += (unsigned)l.chunks;
        }
        /* The chain is the kept prefix and the new checkpoint (rule 4). */
        size_t want_n = keep + (pos > tip ? 1 : 0);
        if (!w->dirty) V(ds4_kvchunk_chain_len(s->ch) == want_n);
        for (size_t i = 0; i < keep && i < ds4_kvchunk_chain_len(s->ch) && !w->dirty; i++) {
            ds4_kvchunk_checkpoint cp = ds4_kvchunk_chain_at(s->ch, i);
            V(cp.end == b.c[i].end && !memcmp(cp.hash.b, b.c[i].h.b, 32));
        }
        if (ds4_kvchunk_chain_len(s->ch) && !w->dirty) {
            ds4_kvchunk_checkpoint last =
                ds4_kvchunk_chain_at(s->ch, ds4_kvchunk_chain_len(s->ch) - 1);
            V(last.end == pos && !memcmp(last.hash.b, target.b, 32));
        }
        uint32_t ni;
        const int *ids = ds4_kvchunk_chain_ids(s->ch, &ni);
        V(ni == pos && !memcmp(ids, s->f.tok, pos * sizeof(int)));
        /* The chain's files exist and are at least as new as the clock (S4). */
        for (size_t i = 0; i < ds4_kvchunk_chain_len(s->ch); i++) {
            ds4_kvchunk_checkpoint cp = ds4_kvchunk_chain_at(s->ch, i);
            const ofile *o = o_find(&d1, &cp.hash, false);
            V(chain_file_ok(&*w, &d1, &cp.hash) && (!o_usable(o) || o->end == cp.end));
            if (o_usable(o)) V(o->mtime >= (long long)clk);
        }
        const ofile *tc = o_find(&d1, &target, false);
        const ofile *thd = o_find(&d1, &target, true);
        if (r.kind == NEW && tc) {
            V(tc->keyed == keyed);
            if (keyed) {
                V(tc->tlen == t.n && o_text_matches(tc, t.b, t.n));
                V(tc->tool == tool_len);
                V(!tool_len || !memcmp(tc->tool_map, tool, tool_len));
            }
        }
        /* The head: written exactly when the design says (T rule). */
        bool always = trig == DS4_KVCHUNK_TRIGGER_SYSTEM_END || trig == DS4_KVCHUNK_TRIGGER_EVICT ||
                      trig == DS4_KVCHUNK_TRIGGER_SHUTDOWN;
        /* A head file already under the name stays with it, also when the chunk
         * under the name was a foreign file that this save replaced. */
        const ofile *had = o_find(&d0, &target, true);
        bool had_head = had && had->kind == K_VALID;
        uint32_t last_head = 0;
        const ofile *c0 = r.kind == NEW ? (keep ? o_find(&d0, &parent, false) : NULL)
                                        : o_find(&d0, &target, false);
        const ofile *path[200];
        size_t np;
        if (c0 && o_path(&d0, c0, path, &np, &fx->root)) {
            for (size_t j = np; j > 0; j--) {
                if (o_head_of(&d0, path[j - 1])) {
                    last_head = path[j - 1]->end;
                    break;
                }
            }
        }
        bool t_rule = (uint64_t)(pos - last_head) * ROW >= HEAD;
        /* The reclaim never takes the head of the pending target, so a head
         * file under that name (a foreign one, which the rename would
         * replace) counts with the new head against the head budget. */
        const uint64_t kept_head_bytes = had ? had->size : 0;
        bool wanted = !had_head && cur == pos && (always || t_rule) &&
                      fx->head_budget >= kept_head_bytes + 32 + HEAD;
        if (!w->dirty) V(r.head_written == (wanted && !fail_head));
        if (wanted && fail_head && !w->dirty) {
            w->cv.save_head_lost++;
            V(!thd);                          /* a failed head leaves no file */
        }
        if (r.head_written) {
            w->cv.save_head++;
            if (!w->dirty) V(thd && thd->kind == K_VALID && thd->hcursor == pos);
        }
        if (thd && thd->kind == K_VALID && r.kind != NEW) V(thd->mtime >= (long long)clk);
        if (r.kind == NEW) V(sum_chunks(&d1) <= fx->chunk_budget || w->dirty);   /* S6 */
        if (r.head_written) V(sum_heads(&d1) <= fx->head_budget || w->dirty);
        if (!w->dirty && !w->over) {
            V(sum_heads(&d1) <= fx->head_budget);
            V(sum_chunks(&d1) <= fx->chunk_budget);
        }
        if (w->over && sum_heads(&d1) <= fx->head_budget && sum_chunks(&d1) <= fx->chunk_budget) {
            w->over = false;
        }
    }
    for (int i = 0; i < NS; i++) {
        if (&w->s[i] == s) continue;
        chain_snap now;
        snap_chain(w->s[i].ch, &now);
        V(chain_snap_eq(&now, &others[i]));          /* only the saver's chain moves */
    }
    if (!ok) {
        chain_snap now;
        snap_chain(s->ch, &now);
        V(chain_snap_eq(&now, &b));                  /* nothing committed */
    }
    oracle_dir(w, &d1, false);
    odir_free(&d0);
    odir_free(&d1);
}

static void op_load(world *w) {
    sess *s = &w->s[rn(&w->r, NS)];
    fixture *fx = &w->fx;
    int t[MAXT];
    uint32_t n = 0;
    unsigned k = rn(&w->r, 100);
    if (k < 45 && w->n_hist) {
        size_t h = rn(&w->r, (uint32_t)w->n_hist);
        n = rn(&w->r, w->hist[h].n + 1);
        memcpy(t, w->hist[h].tok, n * sizeof(int));
    } else if (k < 90) {
        sess *o = &w->s[rn(&w->r, NS)];
        n = rn(&w->r, o->n + 1);
        memcpy(t, o->f.tok, n * sizeof(int));
    } else {
        n = rn(&w->r, 10);
        for (uint32_t i = 0; i < n; i++) t[i] = draw_tok(&w->r);
    }
    if (n && pct(&w->r, 12)) t[rn(&w->r, n)] = draw_tok(&w->r);
    static const char *const tails[] = {"", "next", "?", "zz,"};
    text_buf q;
    vtext(t, n, tails[rn(&w->r, 4)], &q);
    bool null_text = pct(&w->r, 3);
    bool inject = !w->dirty && pct(&w->r, 5);

    odir d0;
    odir_read(fx, &d0);
    chain_snap before[NS];
    for (int i = 0; i < NS; i++) snap_chain(w->s[i].ch, &before[i]);
    const fake sf0 = s->f;
    ocand best;
    memset(&best, 0, sizeof(best));
    size_t n_cand = 0, n_equal = 0;
    bool have = !null_text && o_best(&d0, &fx->root, q.b, q.n, &best, &n_cand, &n_equal);

    bool inject_head = inject && pct(&w->r, 40);
    s->f.fail_load_rows = inject && !inject_head;
    s->f.fail_load_head = inject_head;
    ds4_kvchunk_store_load_result lr;
    uint64_t now = world_now(w);
    const uint64_t clk = now - now % 60;
    ds4_kvchunk_store_load_status st =
        ds4_kvchunk_store_load(fx->st, &s->f, s->ch, null_text ? NULL : q.b,
                               null_text ? 0 : q.n, now, &lr, err, sizeof(err));
    s->f.fail_load_rows = false;
    odir d1;
    odir_read(fx, &d1);
    V(dir_only_shrank(&d0, &d1, false));
    /* A load deletes only what an outside fault made bad (S5), and says so. */
    size_t gone = 0;
    for (size_t i = 0; i < d0.n; i++) {
        if (in_dir(&d1, d0.f[i].name)) continue;
        gone++;
        V(hash_faulted(w, d0.f[i].name));
    }
    V(gone == 0 || lr.files_dropped > 0);
    if (!w->dirty) V((gone == 0) == (lr.files_dropped == 0));   /* a file already gone counts too */
    if (lr.files_dropped) w->cv.load_dropped++;
    for (int i = 0; i < NS; i++) {
        if (&w->s[i] == s && st == DS4_KVCHUNK_STORE_HIT) continue;
        chain_snap now_c;
        snap_chain(w->s[i].ch, &now_c);
        V(chain_snap_eq(&now_c, &before[i]));
    }

    if (st == MISS) {
        w->cv.load_miss++;
        V(!have);                           /* a miss only when no chain matches */
        V(s->f.begins == sf0.begins && s->f.valid == sf0.valid && s->f.pos == sf0.pos);
        V(dir_only_shrank(&d0, &d1, true)); /* nothing touched */
        V(lr.tokens == NULL && lr.tool_map == NULL);
    } else if (st == FAILED) {
        w->cv.load_failed++;
        V(inject && have && best.head_end > 0);
        V(!s->f.valid);
        V(d1.n == d0.n && dir_only_shrank(&d0, &d1, true));   /* S5: delete nothing */
        V(lr.tokens == NULL);
    } else {
        V(have);
        V(!(inject && best.head_end > 0));
        size_t cl = ds4_kvchunk_chain_len(s->ch);
        V(cl > 0);
        if (have && cl > 0) {
            ds4_kvchunk_hash leaf = ds4_kvchunk_chain_at(s->ch, cl - 1).hash;
            const ofile *m = o_find(&d1, &leaf, false);
            V(o_usable(m) && o_text_matches(m, q.b, q.n));
            const ofile *path[200];
            size_t np = 0;
            V(m && o_path(&d1, m, path, &np, &fx->root));
            uint32_t he = 0;
            size_t head_at = 0;
            for (size_t j = np; j > 0; j--) {
                if (o_head_of(&d1, path[j - 1])) {
                    he = path[j - 1]->end;
                    head_at = j;
                    break;
                }
            }
            /* The best match: the largest head end, then the longest match. */
            V(he == best.head_end && m && m->tlen == best.leaf->tlen);
            V(lr.n_tokens == m->end && lr.head_end == he && lr.text_len == m->tlen);
            V(cl == np);
            uint32_t at = 0;
            for (size_t j = 0; j < np && j < cl; j++) {
                ds4_kvchunk_checkpoint cp = ds4_kvchunk_chain_at(s->ch, j);
                V(!memcmp(cp.hash.b, path[j]->h.b, 32) && cp.end == path[j]->end);
                V(lr.tokens && !memcmp(lr.tokens + at, path[j]->ids,
                                       (path[j]->end - path[j]->start) * sizeof(int)));
                at += path[j]->end - path[j]->start;
                V(path[j]->mtime >= (long long)clk);               /* S4: touched */
            }
            if (head_at) {
                const ofile *hf = o_find(&d1, &path[head_at - 1]->h, true);
                V(hf && hf->mtime >= (long long)clk);
            }
            /* The tool map of the match, and only that. */
            V(lr.tool_map_len == m->tool);
            V(m->tool == 0 ? lr.tool_map == NULL
                           : (lr.tool_map && !memcmp(lr.tool_map, m->tool_map, m->tool)));
            if (m->tool) w->cv.load_tool++;
            if (n_equal) w->cv.load_rule5++;
            /* What the engine holds: the rows and head of the ids it returned. */
            if (he) {
                V(s->f.valid && !s->f.loading && s->f.pos == he);
                V(!memcmp(s->f.tok, lr.tokens, he * sizeof(int)));
                V(s->f.begins == sf0.begins + 1 && s->f.head_loads == sf0.head_loads + 1);
                V(s->f.rows_loads == sf0.rows_loads + (int)head_at);
                if (he == m->end) w->cv.load_hit_full++;
                else w->cv.load_hit_replay++;
            } else {
                V(s->f.begins == sf0.begins);       /* no head: no state loaded */
                w->cv.load_hit_nohead++;
            }
        }
        /* The caller replays the ids and tokenizes the rest of the request. */
        if (lr.tokens) {
            int nt[MAXT];
            uint32_t m_n = lr.n_tokens;
            memcpy(nt, lr.tokens, m_n * sizeof(int));
            uint32_t ext = rn(&w->r, 6);
            for (uint32_t i = 0; i < ext && m_n < LIMIT; i++) nt[m_n++] = draw_tok(&w->r);
            s_set(s, nt, m_n);
        }
    }
    if (st == FAILED) {
        ds4_kvchunk_chain_reset(s->ch);       /* what the server does */
        s_set(s, NULL, 0);
    }
    ds4_kvchunk_store_load_result_free(&lr);
    oracle_dir(w, &d1, false);
    odir_free(&d0);
    odir_free(&d1);
}

static void op_reopen(world *w) {
    fixture *fx = &w->fx;
    bool inject = w->faults && pct(&w->r, 60);
    const bool was_dirty = w->dirty;
    fx_close(fx);
    if (pct(&w->r, 15)) {                    /* the next run has other budgets */
        static const uint64_t cb[] = {2500, 5000, 9000, 20000, BIG};
        static const uint64_t hb[] = {1056, 3200, 9000, BIG};
        fx->chunk_budget = cb[rn(&w->r, 5)];
        fx->head_budget = hb[rn(&w->r, 4)];
        w->over = true;                      /* until the sums are known to fit */
    }
    if (inject) {
        unsigned nf = 1 + rn(&w->r, 3);
        for (unsigned i = 0; i < nf; i++) {
            if (pct(&w->r, 70)) fault_one(w, false, 0);
            else fault_junk(w);
        }
        w->cv.reopen_faulted++;
    }
    odir pre;
    odir_read(fx, &pre);
    fx_open(fx);
    w->dirty = false;
    w->cv.reopen++;
    odir post;
    odir_read(fx, &post);
    /* S1 and rule 8: open deletes the temps, the files the layout rejects and
     * the orphan heads, and nothing else. */
    V(post.n_tmp == 0);
    for (size_t i = 0; i < pre.n; i++) {
        const ofile *o = &pre.f[i];
        bool exp;
        if (!o->head) {
            exp = o->kind != K_BAD;
        } else {
            const ofile *c = o_find(&pre, &o->h, false);
            exp = o->kind != K_BAD && c && c->kind != K_BAD &&
                  (o->kind == K_FOREIGN || c->kind == K_FOREIGN || o->hcursor == c->end);
        }
        bool present = in_dir(&post, o->name);
        V(exp == present);
        if (!exp && present == false) w->cv.reopen_dropped++;
    }
    V(post.n <= pre.n && dir_only_shrank(&pre, &post, true));
    if (inject || was_dirty || pct(&w->r, 50)) {
        for (int i = 0; i < NS; i++) ds4_kvchunk_chain_reset(w->s[i].ch);   /* a new process */
    }
    oracle_dir(w, &post, true);
    odir_free(&pre);
    odir_free(&post);
}

static void op_fault_open(world *w) {
    if (!w->faults) return;
    if (pct(&w->r, 15)) {
        ds4_kvchunk_hash h = hval((uint8_t)(0xd0 + rn(&w->r, 8)));
        char name[80];
        name_of(&h, false, name);
        strcat(name, ".tmp");
        write_file(&w->fx, name, "partial", 7, clock_at(-60));
        note_faulted(w, name);
        return;
    }
    if (fault_one(w, true, 1)) {
        w->dirty = true;
        w->cv.mid_faults++;
    }
}

static void op_clock(world *w) {
    unsigned k = rn(&w->r, 100);
    if (k < 55) {
        w->minute += (int)rn(&w->r, 3);
    } else if (k < 88) {
        w->minute += 1 + (int)rn(&w->r, 30);
    } else if (k < 96) {
        w->minute -= 1 + (int)rn(&w->r, 5);
        w->cv.clock_back++;
    } else {
        w->minute -= 100 + (int)rn(&w->r, 100);
        w->cv.clock_back++;
    }
    if (w->minute > w->max_minute) w->max_minute = w->minute;
}

static void world_init(world *w, unsigned long seed, bool faults) {
    memset(w, 0, sizeof(*w));
    w->seed = seed;
    w->r.s = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
    for (int i = 0; i < 8; i++) rn64(&w->r);
    static const uint64_t cb[] = {0, 2500, 5000, 9000, 20000, BIG};
    static const uint64_t hb[] = {0, 1056, 3200, 9000, BIG};
    fx_init(&w->fx, cb[rn(&w->r, 6)], hb[rn(&w->r, 5)]);
    for (size_t i = 0; i < sizeof(KEEPERS) / sizeof(KEEPERS[0]); i++) {
        write_file(&w->fx, KEEPERS[i], "old store bytes", 15, clock_at(-60));
    }
    fx_open(&w->fx);
    for (int i = 0; i < NS; i++) w->s[i].ch = ds4_kvchunk_chain_new();
    w->minute = 100;
    w->max_minute = 100;
    w->faults = faults;
}

static void world_done(world *w) {
    for (int i = 0; i < NS; i++) ds4_kvchunk_chain_free(w->s[i].ch);
    fx_done(&w->fx);
}

static void world_step(world *w) {
    cur_step++;
    cur_dirty = w->dirty;
    w->cv.steps++;
    if (pct(&w->r, 30)) w->minute++;
    if (w->minute > w->max_minute) w->max_minute = w->minute;
    unsigned k = rn(&w->r, 100);
    if (k < 17) op_grow(w);
    else if (k < 22) op_rewind(w);
    else if (k < 28) op_adopt(w);
    else if (k < 58) op_save(w);
    else if (k < 82) op_load(w);
    else if (k < 87) op_reopen(w);
    else if (k < 91) op_fault_open(w);
    else op_clock(w);
    if (pct(&w->r, 12)) remember(w);
}

static void world_run(unsigned long seed, bool faults, int steps, cover *total) {
    world *w = malloc(sizeof(*w));
    cur_seed = seed;
    cur_step = 0;
    viol_base = viol;
    world_init(w, seed, faults);
    for (int i = 0; i < steps; i++) world_step(w);
    /* A last reopen: the store must still open and hold every guarantee. */
    op_reopen(w);
    unsigned *dst = (unsigned *)total, *src = (unsigned *)&w->cv;
    for (size_t i = 0; i < sizeof(cover) / sizeof(unsigned); i++) dst[i] += src[i];
    world_done(w);
    free(w);
}

/* ---- targeted tests of the gaps the model cannot reach by chance ---- */

/* Rule 6 after a clock step back: a chunk the scan dropped is saved again
 * below children that are still on disk.  The new file takes its newest
 * child's time, so no parent is older than a child. */
static void test_rewrite_below_children_after_clock_step_back(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int t[60];
    seq(t, 60, 21);
    ds4_kvchunk_hash h20 = th(&f.root, t, 20), h40 = th(&h20, t + 20, 20);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 20);
    CHECK(save(&f, &s, ch, 20, CUT, true, NULL, at(10), &r));
    prefill(&s, t, 40);
    CHECK(save(&f, &s, ch, 40, EVICT, true, NULL, at(12), &r));
    fx_close(&f);
    cut_one(&f, &h20, false);                       /* the power loss */
    fx_open(&f);
    CHECK(!on_disk(&f, &h20, false) && on_disk(&f, &h40, false));
    check_index(&f);

    /* A new process, a clock that is minutes behind the children. */
    fake s2 = {0};
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    prefill(&s2, t, 20);
    CHECK(save(&f, &s2, ch2, 20, CUT, true, NULL, at(3), &r));
    CHECK(r.kind == NEW && r.chunk_written);
    CHECK(disk_mtime(&f, &h20, false) >= disk_mtime(&f, &h40, false));
    check_rule6(&f);
    check_index(&f);
    CHECK(f.rule6_warnings == 0);
    /* The children are reachable again, and a load touches in order. */
    fake s3 = {0};
    ds4_kvchunk_chain *ch3 = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_load_result lr;
    CHECK(load(&f, &s3, ch3, t, 40, at(1), &lr) == HIT && lr.n_tokens == 40);
    ds4_kvchunk_store_load_result_free(&lr);
    check_rule6(&f);
    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_chain_free(ch2);
    ds4_kvchunk_chain_free(ch3);
    fx_done(&f);
}

/* A text key of zero length is a key: the tokens render to nothing, so every
 * request starts with it.  It is a valid match, the longer key wins, and
 * "no text" is not "empty text". */
static void test_empty_text_key(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int t[40];
    seq(t, 40, 22);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_args a;
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 20);
    memset(&a, 0, sizeof(a));
    a.session = &s;
    a.chain = ch;
    a.tokens = s.tok;
    a.n_tokens = 20;
    a.pos = 20;
    a.trigger = EVICT;
    a.text = "";
    a.text_len = 0;
    const ds4_kvchunk_chain *live[1] = {ch};
    a.live = live;
    a.n_live = 1;
    a.now = at(0);
    CHECK(ds4_kvchunk_store_save(f.st, &a, &r, err, sizeof(err)) && r.kind == NEW);
    ds4_kvchunk_hash h20 = th(&f.root, t, 20);
    size_t n;
    uint8_t *b = read_file(&f, &h20, false, &n);
    CHECK(b && b[5] == 1 && get64(b + 80) == 0);
    free(b);

    ds4_kvchunk_store_load_result lr;
    fake s2 = {0};
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    static const char *const reqs[] = {"", "anything at all", "\xff\x01 binary"};
    for (size_t i = 0; i < 3; i++) {
        CHECK(ds4_kvchunk_store_load(f.st, &s2, ch2, reqs[i], strlen(reqs[i]), at(1), &lr, err,
                                     sizeof(err)) == HIT);
        CHECK(lr.n_tokens == 20 && lr.text_len == 0 && lr.head_end == 20);
        ds4_kvchunk_store_load_result_free(&lr);
    }
    CHECK(ds4_kvchunk_store_load(f.st, &s2, ch2, NULL, 0, at(1), &lr, err, sizeof(err)) == MISS);
    fx_close(&f);
    fx_open(&f);
    CHECK(ds4_kvchunk_store_load(f.st, &s2, ch2, "x", 1, at(2), &lr, err, sizeof(err)) == HIT);
    ds4_kvchunk_store_load_result_free(&lr);
    check_index(&f);

    /* A longer key beats the empty one for a request that starts with it. */
    prefill(&s, t, 40);
    CHECK(save(&f, &s, ch, 40, EVICT, true, NULL, at(3), &r) && r.kind == NEW);
    CHECK(load(&f, &s2, ch2, t, 40, at(4), &lr) == HIT && lr.n_tokens == 40);
    ds4_kvchunk_store_load_result_free(&lr);
    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_chain_free(ch2);
    fx_done(&f);
}

/* A text key is bytes, not a C string. */
static void test_binary_text_key(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int t[20];
    seq(t, 20, 23);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_args a;
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 20);
    memset(&a, 0, sizeof(a));
    static const char key[] = {'a', 0, 'b', (char)0xff, 0};
    a.session = &s;
    a.chain = ch;
    a.tokens = s.tok;
    a.n_tokens = 20;
    a.pos = 20;
    a.trigger = EVICT;
    a.text = key;
    a.text_len = 5;                 /* the last NUL is part of the key */
    const ds4_kvchunk_chain *live[1] = {ch};
    a.live = live;
    a.n_live = 1;
    a.now = at(0);
    CHECK(ds4_kvchunk_store_save(f.st, &a, &r, err, sizeof(err)));
    ds4_kvchunk_store_load_result lr;
    fake s2 = {0};
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    static const char hit[] = {'a', 0, 'b', (char)0xff, 0, 'z'};
    static const char miss1[] = {'a', 0, 'b', (char)0xff, 1, 'z'};
    static const char miss2[] = {'a', 0, 'b', (char)0xff};
    static const char miss3[] = {'a', 0, 'c', (char)0xff, 0, 'z'};
    CHECK(ds4_kvchunk_store_load(f.st, &s2, ch2, hit, sizeof(hit), at(1), &lr, err, sizeof(err)) == HIT);
    CHECK(lr.text_len == 5);
    ds4_kvchunk_store_load_result_free(&lr);
    CHECK(ds4_kvchunk_store_load(f.st, &s2, ch2, miss1, sizeof(miss1), at(1), &lr, err, sizeof(err)) == MISS);
    CHECK(ds4_kvchunk_store_load(f.st, &s2, ch2, miss2, sizeof(miss2), at(1), &lr, err, sizeof(err)) == MISS);
    CHECK(ds4_kvchunk_store_load(f.st, &s2, ch2, miss3, sizeof(miss3), at(1), &lr, err, sizeof(err)) == MISS);
    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_chain_free(ch2);
    fx_done(&f);
}

/* Arguments the header forbids fail with a message, change no file and no
 * chain, and do not crash. */
static void test_save_bad_arguments(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int t[20];
    seq(t, 20, 24);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    prefill(&s, t, 20);
    const ds4_kvchunk_chain *live[1] = {ch};
    ds4_kvchunk_store_save_args base;
    memset(&base, 0, sizeof(base));
    base.session = &s;
    base.chain = ch;
    base.tokens = s.tok;
    base.n_tokens = 20;
    base.pos = 20;
    base.trigger = EVICT;
    base.live = live;
    base.n_live = 1;
    base.now = at(0);
    ds4_kvchunk_store_save_args bad[6];
    for (int i = 0; i < 6; i++) bad[i] = base;
    bad[0].chain = NULL;
    bad[1].tokens = NULL;
    bad[2].text_len = 3;                           /* a length without a text */
    bad[3].tool_map_len = 3;                       /* a tool map without a text */
    bad[3].tool_map = "abc";
    bad[4].text = "x";
    bad[4].text_len = 1;
    bad[4].tool_map_len = 3;                       /* a length without a map */
    bad[5].live = NULL;
    bad[5].n_live = 1;
    for (int i = 0; i < 6; i++) {
        ds4_kvchunk_store_save_result r;
        err[0] = 0;
        CHECK(!ds4_kvchunk_store_save(f.st, &bad[i], &r, err, sizeof(err)));
        CHECK(err[0] != 0 && !r.chunk_written && !r.head_written);
        CHECK(count_suffix(&f, ".kvc") == 0 && count_suffix(&f, ".kvh") == 0 &&
              count_suffix(&f, ".tmp") == 0);
        CHECK(ds4_kvchunk_chain_len(ch) == 0 && stats(&f).entries == 0);
    }
    /* Positions the plan refuses, with the message of the plan. */
    ds4_kvchunk_store_save_args a = base;
    ds4_kvchunk_store_save_result r;
    a.pos = 0;
    CHECK(!ds4_kvchunk_store_save(f.st, &a, &r, err, sizeof(err)) && err[0]);
    a.pos = 21;
    CHECK(!ds4_kvchunk_store_save(f.st, &a, &r, err, sizeof(err)) && err[0]);
    CHECK(count_suffix(&f, ".kvc") == 0);
    CHECK(ds4_kvchunk_store_save(f.st, &base, &r, err, sizeof(err)) && r.kind == NEW);
    ds4_kvchunk_chain_free(ch);
    fx_done(&f);
}

/* The write fails at every byte, as a full disk does (RLIMIT_FSIZE).  A
 * failed save leaves no file and no temp file and commits nothing (S3), and
 * the retry covers the whole interval.  A failed head keeps its chunk. */
static void test_write_failure_at_every_byte(void) {
    signal(SIGXFSZ, SIG_IGN);
    struct rlimit saved;
    CHECK(getrlimit(RLIMIT_FSIZE, &saved) == 0);
    const long chunk_sz = CHUNK20, head_sz = 32 + HEAD;
    int t[20];
    seq(t, 20, 25);
    const ds4_kvchunk_hash root0 = hval(0x5a);
    ds4_kvchunk_hash h20 = th(&root0, t, 20);
    /* The limit is per file: the chunk needs chunk_sz, the head head_sz. */
    for (long limit = 0; limit <= head_sz + 3; limit += limit < chunk_sz + 40 ? 1 : 11) {
        fixture f;
        fx_init(&f, BIG, BIG);
        fx_open(&f);
        fake s = {0};
        ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
        ds4_kvchunk_store_save_result r;
        prefill(&s, t, 20);
        struct rlimit lim = {(rlim_t)limit, saved.rlim_max};
        CHECK(setrlimit(RLIMIT_FSIZE, &lim) == 0);
        bool ok = save(&f, &s, ch, 20, EVICT, true, NULL, at(0), &r);
        CHECK(setrlimit(RLIMIT_FSIZE, &saved) == 0);
        CHECK(count_suffix(&f, ".tmp") == 0);
        if (limit < chunk_sz) {
            CHECK(!ok && err[0] != 0);
            CHECK(!r.chunk_written && !r.head_written);
            CHECK(count_suffix(&f, ".kvc") == 0 && count_suffix(&f, ".kvh") == 0);
            CHECK(ds4_kvchunk_chain_len(ch) == 0 && stats(&f).entries == 0);
            /* The retry covers the interval and the store is whole. */
            CHECK(save(&f, &s, ch, 20, EVICT, true, NULL, at(1), &r));
            CHECK(r.kind == NEW && r.chunk_written && r.head_written);
        } else if (limit < head_sz) {
            CHECK(ok && r.chunk_written && !r.head_written);
            CHECK(count_suffix(&f, ".kvc") == 1 && count_suffix(&f, ".kvh") == 0);
            CHECK(disk_size(&f, &h20, false) == chunk_sz);
            CHECK(save(&f, &s, ch, 20, EVICT, true, NULL, at(1), &r));
            CHECK(r.kind == SAME && !r.chunk_written && r.head_written);
        } else {
            CHECK(ok && r.chunk_written && r.head_written);
        }
        CHECK(disk_size(&f, &h20, false) == chunk_sz && disk_size(&f, &h20, true) == head_sz);
        check_index(&f);
        fx_close(&f);
        fx_open(&f);
        check_index(&f);
        CHECK(stats(&f).entries == 1 && stats(&f).heads == 1);
        fake s2 = {0};
        ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
        ds4_kvchunk_store_load_result lr;
        CHECK(load(&f, &s2, ch2, t, 20, at(2), &lr) == HIT && lr.head_end == 20);
        ds4_kvchunk_store_load_result_free(&lr);
        ds4_kvchunk_chain_free(ch);
        ds4_kvchunk_chain_free(ch2);
        fx_done(&f);
        if (failures) {
            fprintf(stderr, "write failure sweep stopped at limit %ld\n", limit);
            return;
        }
    }
}

/* A directory with a store's name, and a store's planned name taken by a
 * directory: open does not fail, the directory survives, and a save that
 * cannot rename fails clean. */
static void test_directories_with_store_names(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    int t[20];
    seq(t, 20, 26);
    ds4_kvchunk_hash h20 = th(&f.root, t, 20), hx = hval(0x44);
    char name[80], p[700];
    name_of(&hx, false, name);
    path_of(&f, name, p);
    CHECK(mkdir(p, 0700) == 0);
    name_of(&hx, true, name);
    path_of(&f, name, p);
    CHECK(mkdir(p, 0700) == 0);
    name_of(&hx, false, name);
    strcat(name, ".tmp");
    path_of(&f, name, p);
    CHECK(mkdir(p, 0700) == 0);
    name_of(&h20, false, name);
    path_of(&f, name, p);
    CHECK(mkdir(p, 0700) == 0);                     /* the planned chunk's name */
    fx_open(&f);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 20);
    CHECK(!save(&f, &s, ch, 20, EVICT, true, NULL, at(0), &r));
    CHECK(err[0] != 0 && !r.chunk_written && ds4_kvchunk_chain_len(ch) == 0);
    CHECK(count_suffix(&f, ".tmp") == 1);           /* only the directory that was there */
    CHECK(rmdir(p) == 0);
    CHECK(save(&f, &s, ch, 20, EVICT, true, NULL, at(1), &r) && r.kind == NEW);
    fake s2 = {0};
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_load_result lr;
    CHECK(load(&f, &s2, ch2, t, 20, at(2), &lr) == HIT && lr.head_end == 20);
    ds4_kvchunk_store_load_result_free(&lr);
    check_index(&f);
    name_of(&hx, false, name);
    path_of(&f, name, p);
    CHECK(rmdir(p) == 0);
    name_of(&hx, true, name);
    path_of(&f, name, p);
    CHECK(rmdir(p) == 0);
    name_of(&hx, false, name);
    strcat(name, ".tmp");
    path_of(&f, name, p);
    CHECK(rmdir(p) == 0);
    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_chain_free(ch2);
    fx_done(&f);
}

/* A file whose ids do not give its name is never used (S5).  Here one
 * conversation's chunk file is copied under another's name: the load drops
 * the copy and returns only the ids of the file that is what its name says. */
static void test_wrong_content_under_a_name(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int a[40], c[20];
    seq(a, 40, 27);
    seq(c, 20, 28);
    ds4_kvchunk_hash a20 = th(&f.root, a, 20), a40 = th(&a20, a + 20, 20);
    ds4_kvchunk_hash c20 = th(&f.root, c, 20);
    fake sa = {0}, sc = {0};
    ds4_kvchunk_chain *ca = ds4_kvchunk_chain_new(), *cc = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&sa, a, 20);
    CHECK(save(&f, &sa, ca, 20, CUT, true, NULL, at(0), &r));
    prefill(&sa, a, 40);
    CHECK(save(&f, &sa, ca, 40, CUT, true, NULL, at(1), &r));
    prefill(&sc, c, 20);
    CHECK(save(&f, &sc, cc, 20, CUT, true, NULL, at(2), &r));
    fx_close(&f);
    char from[80], to[80];
    name_of(&c20, false, from);
    name_of(&a40, false, to);
    cp_file(&f, from, to);                           /* the copy has c's header and ids */
    CHECK(disk_size(&f, &a40, false) == disk_size(&f, &c20, false));
    {
        /* Newer than c's own file, so the load tries the copy first. */
        char path[700];
        path_of(&f, to, path);
        struct timespec nt = {(time_t)clock_at(100), 0};
        set_mtime(path, &nt);
    }
    fx_open(&f);
    check_index(&f);

    /* The request of conversation c: its own chunk, and the copy under a
     * name that is not its hash.  Either way the ids are c's. */
    fake s2 = {0};
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_load_result lr;
    CHECK(load(&f, &s2, ch2, c, 20, at(3), &lr) == HIT);
    CHECK(lr.files_dropped == 1 && !on_disk(&f, &a40, false));   /* S5: the copy is dropped */
    CHECK(lr.n_tokens == 20 && same_ids(lr.tokens, c, 20));
    ds4_kvchunk_store_load_result_free(&lr);
    /* The request of conversation a, at 40 tokens: the file named a40 is not
     * a40.  The load must not hand out c's ids as a's. */
    fake s3 = {0};
    ds4_kvchunk_chain *ch3 = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_load_status st = load(&f, &s3, ch3, a, 40, at(4), &lr);
    CHECK(st == HIT || st == MISS);
    if (st == HIT) {
        CHECK(lr.n_tokens == 20 && same_ids(lr.tokens, a, 20));
        CHECK(same_ids(s3.tok, a, s3.pos));
    }
    ds4_kvchunk_store_load_result_free(&lr);
    ds4_kvchunk_chain_free(ca);
    ds4_kvchunk_chain_free(cc);
    ds4_kvchunk_chain_free(ch2);
    ds4_kvchunk_chain_free(ch3);
    fx_done(&f);
}

/* Files of another state identity share the directory: never candidates
 * (I4), they count against the budget, and they are the first to age out. */
static void test_other_root_ages_out(void) {
    fixture f;
    fx_init(&f, 4 * CHUNK20, BIG);
    fx_open(&f);
    int t[80];
    seq(t, 80, 29);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 20);
    CHECK(save(&f, &s, ch, 20, EVICT, true, NULL, at(0), &r));
    prefill(&s, t, 40);
    CHECK(save(&f, &s, ch, 40, EVICT, true, NULL, at(1), &r));
    ds4_kvchunk_hash old20 = th(&f.root, t, 20), old40 = th(&old20, t + 20, 20);
    fx_close(&f);
    f.root = hval(0x6b);                              /* a new state identity */
    fx_open(&f);
    CHECK(stats(&f).entries == 2);
    fake s2 = {0};
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_load_result lr;
    CHECK(load(&f, &s2, ch2, t, 40, at(5), &lr) == MISS && s2.begins == 0);
    ds4_kvchunk_store_load_result_free(&lr);
    ds4_kvchunk_hash new20 = th(&f.root, t, 20), new40 = th(&new20, t + 20, 20);
    ds4_kvchunk_hash new60 = th(&new40, t + 40, 20);
    prefill(&s2, t, 20);
    CHECK(save(&f, &s2, ch2, 20, CUT, true, NULL, at(5), &r) && r.files_deleted == 0);
    prefill(&s2, t, 40);
    CHECK(save(&f, &s2, ch2, 40, CUT, true, NULL, at(6), &r) && r.files_deleted == 0);
    prefill(&s2, t, 60);
    /* The budget is full: the old identity goes first, the child before its
     * parent where both have one time (rule 6). */
    CHECK(save(&f, &s2, ch2, 60, CUT, true, NULL, at(7), &r) && r.files_deleted == 1);
    CHECK(!on_disk(&f, &old40, false) && on_disk(&f, &old20, false));
    prefill(&s2, t, 80);
    CHECK(save(&f, &s2, ch2, 80, CUT, true, NULL, at(8), &r) && r.files_deleted == 1);
    CHECK(!on_disk(&f, &old20, false));
    CHECK(on_disk(&f, &new20, false) && on_disk(&f, &new40, false) && on_disk(&f, &new60, false));
    check_index(&f);
    check_rule6(&f);
    CHECK(f.rule6_warnings == 0);
    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_chain_free(ch2);
    fx_done(&f);
}

/* Several files of one match cannot be opened (a middle chunk, then a
 * head): the load skips each match that reads one, deletes none, ends, and
 * falls back to the longest match that reads neither. */
static void test_unopenable_middle_and_head(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int t[60];
    seq(t, 60, 30);
    ds4_kvchunk_hash h20 = th(&f.root, t, 20), h40 = th(&h20, t + 20, 20);
    ds4_kvchunk_hash h60 = th(&h40, t + 40, 20);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 20);
    CHECK(save(&f, &s, ch, 20, EVICT, true, NULL, at(0), &r));
    prefill(&s, t, 40);
    CHECK(save(&f, &s, ch, 40, CUT, true, NULL, at(1), &r));
    prefill(&s, t, 60);
    CHECK(save(&f, &s, ch, 60, EVICT, true, NULL, at(2), &r));
    char np[80], p[700], side[710], hp[80], hpath[700], hside[710];
    name_of(&h40, false, np);
    path_of(&f, np, p);
    snprintf(side, sizeof(side), "%s.side", p);
    name_of(&h60, true, hp);
    path_of(&f, hp, hpath);
    snprintf(hside, sizeof(hside), "%s.side", hpath);
    CHECK(rename(p, side) == 0 && symlink(np, p) == 0);
    CHECK(rename(hpath, hside) == 0 && symlink(hp, hpath) == 0);
    fake s2 = {0};
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_load_result lr;
    CHECK(load(&f, &s2, ch2, t, 60, at(3), &lr) == HIT);
    CHECK(lr.files_dropped == 0 && lr.n_tokens == 20 && lr.head_end == 20 && s2.pos == 20);
    ds4_kvchunk_store_load_result_free(&lr);
    CHECK(count_suffix(&f, ".kvc") == 3 && count_suffix(&f, ".kvh") == 2 + 1 - 1);
    check_index(&f);
    CHECK(unlink(p) == 0 && rename(side, p) == 0);
    CHECK(unlink(hpath) == 0 && rename(hside, hpath) == 0);
    fake s3 = {0};
    ds4_kvchunk_chain *ch3 = ds4_kvchunk_chain_new();
    CHECK(load(&f, &s3, ch3, t, 60, at(4), &lr) == HIT && lr.n_tokens == 60 && lr.head_end == 60);
    ds4_kvchunk_store_load_result_free(&lr);
    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_chain_free(ch2);
    ds4_kvchunk_chain_free(ch3);
    fx_done(&f);
}

/* The clock is a number the caller passes: zero, and a second inside the
 * first minute, are clocks. */
static void test_clock_at_the_epoch(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    fx_open(&f);
    int t[60];
    seq(t, 60, 31);
    ds4_kvchunk_hash h20 = th(&f.root, t, 20), h40 = th(&h20, t + 20, 20);
    ds4_kvchunk_hash h60 = th(&h40, t + 40, 20);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&s, t, 20);
    CHECK(save(&f, &s, ch, 20, EVICT, true, NULL, 0, &r));
    prefill(&s, t, 40);
    CHECK(save(&f, &s, ch, 40, CUT, true, NULL, 59, &r));
    prefill(&s, t, 60);
    CHECK(save(&f, &s, ch, 60, CUT, true, NULL, 60, &r));
    CHECK(disk_mtime(&f, &h20, false) == 60 && disk_mtime(&f, &h40, false) == 60);
    CHECK(disk_mtime(&f, &h60, false) == 60);
    check_rule6(&f);
    fx_close(&f);
    fx_open(&f);
    check_index(&f);
    fake s2 = {0};
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_load_result lr;
    CHECK(load(&f, &s2, ch2, t, 60, 7, &lr) == HIT && lr.n_tokens == 60);
    ds4_kvchunk_store_load_result_free(&lr);
    check_rule6(&f);
    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_chain_free(ch2);
    fx_done(&f);
}

/* Open fails with a message when it cannot serve, and does not touch or
 * leak anything: a path that is a file, a parent that is missing, a config
 * without a directory, and each engine call missing. */
static void test_open_errors(void) {
    fixture f;
    fx_init(&f, BIG, BIG);
    ds4_kvchunk_store_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.root = f.root;
    cfg.chunk_budget = cfg.head_budget = BIG;
    cfg.engine = FAKE;

    char file[700], deep[760];
    snprintf(file, sizeof(file), "%s/a-file", f.dir);
    write_file(&f, "a-file", "x", 1, clock_at(-60));
    cfg.dir = file;
    err[0] = 0;
    CHECK(ds4_kvchunk_store_open(&cfg, err, sizeof(err)) == NULL && strstr(err, "a-file"));
    snprintf(deep, sizeof(deep), "%s/missing/child", f.dir);
    cfg.dir = deep;
    err[0] = 0;
    CHECK(ds4_kvchunk_store_open(&cfg, err, sizeof(err)) == NULL && strstr(err, "missing"));
    cfg.dir = NULL;
    err[0] = 0;
    CHECK(ds4_kvchunk_store_open(&cfg, err, sizeof(err)) == NULL && err[0]);
    CHECK(ds4_kvchunk_store_open(NULL, err, sizeof(err)) == NULL);
    CHECK(ds4_kvchunk_store_open(&cfg, NULL, 0) == NULL);        /* no message buffer */

    /* One level is created, and the store opens on it. */
    char one[760];
    snprintf(one, sizeof(one), "%s/made", f.dir);
    cfg.dir = one;
    ds4_kvchunk_store *st = ds4_kvchunk_store_open(&cfg, err, sizeof(err));
    CHECK(st != NULL);
    ds4_kvchunk_store_close(st);
    struct stat sb;
    CHECK(stat(one, &sb) == 0 && S_ISDIR(sb.st_mode));
    ds4_kvchunk_store_close(NULL);                               /* a no-op */
    CHECK(rmdir(one) == 0);

    /* Each of the nine engine calls is needed. */
    cfg.dir = f.dir;
    for (int i = 0; i < 9; i++) {
        ds4_kvchunk_store_config c = cfg;
        void **slot = (void **)&c.engine;
        slot[i] = NULL;
        err[0] = 0;
        CHECK(ds4_kvchunk_store_open(&c, err, sizeof(err)) == NULL && err[0]);
    }
    fx_done(&f);
}

/* KNOWN DEFECT (opt in: KVCHUNK_KNOWN_DEFECTS=1; not part of the default run).
 *
 * The goal of the design is that a new save is never the first to be
 * deleted.  The reclaim orders by file mtime, and the mtime is the caller's
 * clock.  After the clock steps back, the saves made until it catches up are
 * older than every save made before the step, so they are the first victims
 * once their slot has moved on.  Rule 6 holds throughout (decision 3 of the
 * file layer covers only that rule).  A fix: clamp every operation's clock
 * to the newest mtime in the index. */
static void known_defect_new_save_first_victim_after_clock_step_back(void) {
    fixture f;
    fx_init(&f, 2 * CHUNK20, BIG);
    fx_open(&f);
    int o[20], n[20], l[20];
    seq(o, 20, 41);
    seq(n, 20, 42);
    seq(l, 20, 43);
    ds4_kvchunk_hash ho = th(&f.root, o, 20), hn = th(&f.root, n, 20);
    fake so = {0}, sn = {0}, sl = {0};
    ds4_kvchunk_chain *co = ds4_kvchunk_chain_new(), *cn = ds4_kvchunk_chain_new();
    ds4_kvchunk_chain *cl = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    prefill(&so, o, 20);
    CHECK(save(&f, &so, co, 20, EVICT, true, NULL, at(1000), &r));    /* before the step */
    prefill(&sn, n, 20);
    CHECK(save(&f, &sn, cn, 20, EVICT, true, NULL, at(10), &r));      /* after it: the newest save */
    /* Both slots have moved on; a third conversation needs room. */
    f.live[0] = cl;
    f.n_live = 1;
    prefill(&sl, l, 20);
    CHECK(save(&f, &sl, cl, 20, EVICT, true, NULL, at(11), &r) && r.files_deleted == 1);
    CHECK(on_disk(&f, &hn, false));      /* the newest save of the two must survive */
    CHECK(!on_disk(&f, &ho, false));
    ds4_kvchunk_chain_free(co);
    ds4_kvchunk_chain_free(cn);
    ds4_kvchunk_chain_free(cl);
    fx_done(&f);
}

/* S8: the store calls the engine only from save and load, with the session
 * the caller passes, and a refused save or a miss calls it not at all. */
static int eng_calls, eng_wrong_session;
static void *eng_session;

#define ENG_COUNT(sv) do { eng_calls++; if ((sv) != eng_session) eng_wrong_session++; } while (0)
static uint64_t ce_rows_bytes(void *sv, uint32_t a, uint32_t b) { ENG_COUNT(sv); return fk_rows_bytes(sv, a, b); }
static uint64_t ce_head_bytes(void *sv) { ENG_COUNT(sv); return fk_head_bytes(sv); }
static uint64_t ce_row_bytes_per_token(void *sv) { ENG_COUNT(sv); return fk_row_bytes_per_token(sv); }
static int ce_cursor(void *sv, uint32_t *pos) { ENG_COUNT(sv); return fk_cursor(sv, pos); }
static int ce_save_rows(void *sv, FILE *fp, uint32_t a, uint32_t b, char *e, size_t el) {
    ENG_COUNT(sv);
    return fk_save_rows(sv, fp, a, b, e, el);
}
static int ce_save_head(void *sv, FILE *fp, char *e, size_t el) { ENG_COUNT(sv); return fk_save_head(sv, fp, e, el); }
static int ce_load_begin(void *sv, char *e, size_t el) { ENG_COUNT(sv); return fk_load_begin(sv, e, el); }
static int ce_load_rows(void *sv, FILE *fp, uint32_t a, uint32_t b, uint64_t n, char *e, size_t el) {
    ENG_COUNT(sv);
    return fk_load_rows(sv, fp, a, b, n, e, el);
}
static int ce_load_head(void *sv, FILE *fp, uint64_t n, const int *t, uint32_t k, char *e, size_t el) {
    ENG_COUNT(sv);
    return fk_load_head(sv, fp, n, t, k, e, el);
}

static void test_engine_only_from_save_and_load(void) {
    static const ds4_kvchunk_store_engine COUNTING = {
        ce_rows_bytes, ce_head_bytes, ce_row_bytes_per_token, ce_cursor, ce_save_rows,
        ce_save_head, ce_load_begin, ce_load_rows, ce_load_head,
    };
    fixture f;
    fx_init(&f, BIG, BIG);
    f.eng = &COUNTING;
    fx_open(&f);
    int t[40];
    seq(t, 40, 61);
    fake s = {0};
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_store_save_result r;
    eng_session = &s;
    eng_calls = eng_wrong_session = 0;
    prefill(&s, t, 20);
    CHECK(save(&f, &s, ch, 20, EVICT, true, NULL, at(0), &r));
    prefill(&s, t, 40);
    CHECK(save(&f, &s, ch, 40, EVICT, true, NULL, at(1), &r));
    CHECK(eng_calls > 0 && eng_wrong_session == 0);
    /* Open, close, stats, index, a refused save and a miss call it not at all. */
    fx_close(&f);
    eng_calls = 0;
    fx_open(&f);
    CHECK(stats(&f).entries == 2);
    check_index(&f);
    CHECK(!save(&f, &s, ch, 0, EVICT, true, NULL, at(2), &r));      /* position 0 */
    CHECK(!save(&f, &s, ch, 41, EVICT, true, NULL, at(2), &r));     /* past the tokens */
    ds4_kvchunk_store_load_result lr;
    int u[10];
    seq(u, 10, 99);
    CHECK(load(&f, &s, ch, u, 10, at(3), &lr) == MISS);
    ds4_kvchunk_store_load_result_free(&lr);
    CHECK(ds4_kvchunk_store_load(f.st, &s, ch, NULL, 0, at(3), &lr, err, sizeof(err)) == MISS);
    fx_close(&f);
    CHECK(eng_calls == 0);
    fx_open(&f);
    fake s2 = {0};
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    eng_session = &s2;
    CHECK(load(&f, &s2, ch2, t, 40, at(4), &lr) == HIT);
    ds4_kvchunk_store_load_result_free(&lr);
    CHECK(eng_calls > 0 && eng_wrong_session == 0);
    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_chain_free(ch2);
    fx_done(&f);
}

/* ---- tests of the model itself ---- */

/* The generator: rendering, token draws and the random number stream are
 * what make the model reach rule 4 and 5 and the hidden-reasoning case. */
static void test_model_strategies(void) {
    rng_t r = {42};
    int t[100];
    for (int round = 0; round < 200; round++) {
        uint32_t n = 1 + rn(&r, 99);
        for (uint32_t i = 0; i < n; i++) t[i] = draw_tok(&r);
        text_buf full, pre;
        uint32_t k = rn(&r, n + 1);
        vtext(t, n, "", &full);
        vtext(t, k, "", &pre);
        /* The text of a prefix is a byte prefix of the text (what a lookup needs). */
        CHECK(pre.n <= full.n && !memcmp(pre.b, full.b, pre.n));
    }
    char a[16], b[16];
    CHECK(render_tok(4, a) == 0 && render_tok(8, a) == 0 && render_tok(0, a) == 0);   /* hidden */
    static const int pairs[] = {2, 6, 10};
    for (size_t i = 0; i < 3; i++) {
        size_t la = render_tok(pairs[i], a), lb = render_tok(pairs[i] + 1, b);
        CHECK(la > 0 && la == lb && !memcmp(a, b, la));         /* 2k and 2k+1 render alike */
    }
    CHECK(render_tok(1, a) > 0 && render_tok(2, b) > 0 && strcmp(a, b) != 0);
    CHECK(render_tok(1000, a) > 0 && render_tok(1001, b) > 0 && strcmp(a, b) != 0);
    unsigned small = 0, big = 0, hidden = 0;
    for (int i = 0; i < 2000; i++) {
        int id = draw_tok(&r);
        small += id < 12;
        big += id >= 1000;
        hidden += id < 12 && id % 4 == 0;
    }
    CHECK(small > 900 && big > 500 && hidden > 150);
    /* The same seed gives the same run (the reproduction line of a failure). */
    cover c1, c2;
    memset(&c1, 0, sizeof(c1));
    memset(&c2, 0, sizeof(c2));
    world_run(7, true, 120, &c1);
    world_run(7, true, 120, &c2);
    CHECK(!memcmp(&c1, &c2, sizeof(c1)));
    world_run(8, true, 120, &c2);
    CHECK(memcmp(&c1, &c2, sizeof(c1)) != 0);
}

/* The oracle must see what it exists to see.  Each corruption of a store
 * the model built by hand must give a violation; a clean store gives none. */
static void selftest_build(world *w) {
    world_init(w, 99, false);
    sess *s = &w->s[0];
    int t[40];
    seq(t, 40, 77);
    s_set(s, t, 20);
    set_live(w);
    ds4_kvchunk_store_save_result r;
    text_buf tx;
    for (uint32_t pos = 20; pos <= 40; pos += 20) {
        s_set(s, t, pos);
        vtext(t, pos, "", &tx);
        ds4_kvchunk_store_save_args a;
        memset(&a, 0, sizeof(a));
        a.session = &s->f;
        a.chain = s->ch;
        a.tokens = s->f.tok;
        a.n_tokens = pos;
        a.pos = pos;
        a.trigger = EVICT;
        a.text = tx.b;
        a.text_len = tx.n;
        a.live = w->fx.live;
        a.n_live = NS;
        a.now = at(pos / 20);
        CHECK(ds4_kvchunk_store_save(w->fx.st, &a, &r, err, sizeof(err)));
    }
}

static int selftest_violations(world *w) {
    odir d;
    odir_read(&w->fx, &d);
    int before = viol;
    viol_quiet = true;
    oracle_dir(w, &d, false);
    viol_quiet = false;
    int got = viol - before;
    viol = before;
    odir_free(&d);
    return got;
}

static void test_model_oracle_sees_corruption(void) {
    for (int kind = -1; kind < 10; kind++) {
        world w;
        selftest_build(&w);
        ds4_kvchunk_checkpoint c0 = ds4_kvchunk_chain_at(w.s[0].ch, 0);
        ds4_kvchunk_checkpoint c1 = ds4_kvchunk_chain_at(w.s[0].ch, 1);
        char n0[80], n1[80], h1[80], p0[700], p1[700], ph1[700];
        name_of(&c0.hash, false, n0);
        name_of(&c1.hash, false, n1);
        name_of(&c1.hash, true, h1);
        path_of(&w.fx, n0, p0);
        path_of(&w.fx, n1, p1);
        path_of(&w.fx, h1, ph1);
        struct stat sb0, sb1;
        CHECK(stat(p0, &sb0) == 0 && stat(p1, &sb1) == 0);
        FILE *fp;
        switch (kind) {
        case 0:   /* an id changed in place: the ids no longer give the name */
            fp = fopen(p1, "r+b");
            fseek(fp, 136, SEEK_SET);
            fputc(0x55, fp);
            fclose(fp);
            break;
        case 1:   /* a row byte changed: the rows are not the ids' rows */
            fp = fopen(p1, "r+b");
            fseek(fp, 136 + 4 * 20 + 8 + 5, SEEK_SET);
            fputc(0x55, fp);
            fclose(fp);
            break;
        case 2: { /* a parent older than its child (rule 6) */
            struct timespec old = {(time_t)clock_at(-90), 0};
            set_mtime(p0, &old);
            break;
        }
        case 3:   /* a store's temp file nobody made */
            write_file(&w.fx, "00000000000000000000000000000000000000000000000000000000000000aa.kvc.tmp",
                       "x", 1, clock_at(0));
            break;
        case 4:   /* the live chain's file is gone */
            CHECK(unlink(p0) == 0);
            break;
        case 5:   /* a head cut short */
            CHECK(truncate(ph1, sb1.st_size) == 0);
            fp = fopen(ph1, "r+b");
            fseek(fp, 0, SEEK_END);
            fclose(fp);
            CHECK(truncate(ph1, 40) == 0);
            break;
        case 6: { /* a clock that is not a whole minute */
            struct timespec odd = {(time_t)clock_at(50) + 7, 0};
            set_mtime(p1, &odd);
            break;
        }
        case 7:   /* the head of other tokens */
            fp = fopen(ph1, "r+b");
            fseek(fp, 32 + 8, SEEK_SET);
            fputc(0x55, fp);
            fclose(fp);
            break;
        case 8:   /* a file that is not the store's, changed */
            write_file(&w.fx, "README", "x", 1, clock_at(-60));
            break;
        case 9:   /* a head with no chunk */
            CHECK(unlink(p1) == 0);
            break;
        default:
            break;
        }
        int got = selftest_violations(&w);
        if (kind < 0) CHECK(got == 0);
        else if (got == 0) fprintf(stderr, "the oracle missed corruption %d\n", kind);
        if (kind >= 0) CHECK(got > 0);
        world_done(&w);
    }
}

typedef struct {
    const char *name;
    unsigned have, want;
} gate_row;

/* A model run that never reaches the cases it names proves nothing: each
 * case must happen at least this often over the seeds. */
static void coverage_gate(const cover *c) {
    const gate_row rows[] = {
        {"save new chunk", c->save_new, 300},
        {"save at the tip (head only)", c->save_same, 30},
        {"save of an existing chunk", c->save_exists, 10},
        {"save refused by the plan", c->save_refused, 50},
        {"save failed in the engine", c->save_engine_fail, 20},
        {"save refused for room", c->save_no_room, 10},
        {"save after a rewind", c->save_rewound, 30},
        {"head written", c->save_head, 50},
        {"head write failed", c->save_head_lost, 3},
        {"head-only reclaim victim", c->save_head_only_victim, 5},
        {"chunk reclaim victims", c->victims_chunk, 50},
        {"reclaim with two live chains", c->victims_multi_live, 10},
        {"empty text key written", c->save_text_empty, 1},
        {"tool map written", c->save_tool, 50},
        {"load hit, head at the match", c->load_hit_full, 30},
        {"load hit, replay from a head", c->load_hit_replay, 10},
        {"load hit, no head", c->load_hit_nohead, 30},
        {"load miss", c->load_miss, 50},
        {"load failed in the engine", c->load_failed, 2},
        {"load dropped a bad file", c->load_dropped, 3},
        {"load with two chains of one key", c->load_rule5, 10},
        {"load gave a tool map", c->load_tool, 10},
        {"reopen", c->reopen, 50},
        {"reopen after faults", c->reopen_faulted, 20},
        {"reopen dropped a file", c->reopen_dropped, 20},
        {"fault while open", c->mid_faults, 20},
        {"clock stepped back", c->clock_back, 10},
        {"reclaim after a clock step back", c->clock_back_reclaim, 1},
    };
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
        if (rows[i].have < rows[i].want) {
            fprintf(stderr, "model coverage: %s happened %u times, %u needed\n", rows[i].name,
                    rows[i].have, rows[i].want);
            CHECK(rows[i].have >= rows[i].want);
        }
    }
}

/* The randomized model test: many seeds, half with outside faults. */
static void test_random_model(void) {
    unsigned long first = 1, count = 40;
    int steps = 250;
    const char *e = getenv("KVCHUNK_MODEL_SEED");
    if (e && *e) {
        first = strtoul(e, NULL, 10);
        count = 1;
    }
    if ((e = getenv("KVCHUNK_MODEL_COUNT")) && *e) count = strtoul(e, NULL, 10);   /* a longer hunt */
    e = getenv("KVCHUNK_MODEL_STEPS");
    if (e && *e) steps = atoi(e);
    cover total;
    memset(&total, 0, sizeof(total));
    for (unsigned long seed = first; seed < first + count; seed++) {
        int before = viol;
        world_run(seed, seed % 3 != 0, steps, &total);
        if (viol != before) fprintf(stderr, "model seed %lu: %d violations\n", seed, viol - before);
    }
    CHECK(viol == 0);
    if (viol) viol = 0;
    if (!(e = getenv("KVCHUNK_MODEL_SEED")) || !*e) coverage_gate(&total);
    if (getenv("KVCHUNK_MODEL_VERBOSE")) {
        const unsigned *c = (const unsigned *)&total;
        fprintf(stderr, "model counters, in the order of struct cover:");
        for (size_t i = 0; i < sizeof(total) / sizeof(unsigned); i++) fprintf(stderr, " %u", c[i]);
        fprintf(stderr, "\n");
    }
}

int main(int argc, char **argv) {
    if (getenv("KVCHUNK_KNOWN_DEFECTS")) {          /* defects found, not yet fixed */
        known_defect_new_save_first_victim_after_clock_step_back();
        if (failures) fprintf(stderr, "test_kvchunk_store: known defects confirmed (%d failed checks)\n", failures);
        return failures ? 1 : 0;
    }
    if (argc > 1 && !strcmp(argv[1], "model")) {   /* only the model, to reproduce a seed */
        test_random_model();
        return failures ? 1 : 0;
    }
    test_round_trip();
    test_resume_older_head();
    test_fork();
    test_short_at_scan();
    test_short_at_load();
    test_missing_middle();
    test_unopenable();
    test_foreign();
    test_reclaim();
    test_failed_write();
    test_engine_failure();
    test_temps_and_old();
    test_rewrite_below_children_after_clock_step_back();
    test_empty_text_key();
    test_binary_text_key();
    test_save_bad_arguments();
    test_write_failure_at_every_byte();
    test_directories_with_store_names();
    test_wrong_content_under_a_name();
    test_other_root_ages_out();
    test_unopenable_middle_and_head();
    test_clock_at_the_epoch();
    test_open_errors();
    test_engine_only_from_save_and_load();
    test_model_strategies();
    test_model_oracle_sees_corruption();
    test_random_model();
    if (failures) {
        fprintf(stderr, "test_kvchunk_store: %d failures\n", failures);
        return 1;
    }
    printf("test_kvchunk_store: ok\n");
    return 0;
}
