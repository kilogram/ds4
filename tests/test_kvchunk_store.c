/* Tests of the file layer of the disk KV chunk store (ds4_kvchunk_store.c).
 *
 * Plain C: no GPU, no model.  Each test runs in a fresh mkdtemp directory
 * with a fake engine.  The fake's rows blob is a function of each position
 * and its token id, and its head blob is a function of the token list, so a
 * load that hands the engine wrong bytes, wrong ranges or wrong tokens
 * fails.  The test computes file names with its own SHA-256 chain and checks
 * the disk directly: names, headers, sizes, mtimes and rule 6.
 *
 *   test_kvchunk_store */

#include "ds4_kvchunk_store.h"
#include "ds4_sha256.h"

#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
    /* Live chains for every save; none: the saving chain alone. */
    const ds4_kvchunk_chain *live[4];
    size_t n_live;
} fixture;

static void fx_log(void *ud, ds4_kvchunk_store_log_level level, const char *msg) {
    (void)msg;
    fixture *f = ud;
    if (level == DS4_KVCHUNK_STORE_LOG_WARNING) f->warnings++;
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
    cfg.engine = FAKE;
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
    CHECK(r.bytes_written == CHUNK20);
    prefill(&s, t, 40);
    CHECK(save(&f, &s, ch, 40, EVICT, false, NULL, at(1), &r));
    CHECK(r.kind == NEW && r.chunk_written && r.head_written);
    prefill(&s, t, 60);
    CHECK(save(&f, &s, ch, 60, CUT, true, NULL, at(2), &r));
    CHECK(r.kind == NEW && r.chunk_written && !r.head_written);
    /* At an existing checkpoint only the head is written. */
    CHECK(save(&f, &s, ch, 60, EVICT, true, NULL, at(3), &r));
    CHECK(r.kind == SAME && !r.chunk_written && r.head_written);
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

int main(void) {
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
    if (failures) {
        fprintf(stderr, "test_kvchunk_store: %d failures\n", failures);
        return 1;
    }
    printf("test_kvchunk_store: ok\n");
    return 0;
}
