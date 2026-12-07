#include "ds4_kvchunk_store.h"

/* File layer of the disk KV chunk store.  The header states the file layout
 * and the guarantees S1-S8.  Every choice of what to write, touch, load or
 * delete comes from the policy core; this file only performs it. */

#include "ds4_sha256.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define FORMAT_VERSION 1u
#define CHUNK_HDR 136u
#define HEAD_HDR 32u
#define FLAG_TEXT_KEY 0x01u
#define HEX_LEN (2 * DS4_KVCHUNK_HASH_BYTES)
#define NAME_CAP (HEX_LEN + 16)     /* <hex>.kvc.tmp and a NUL */
#define MSG_CAP 512
#define IO_IDS 1024                 /* ids per buffered read or write */

static const char CHUNK_MAGIC[4] = {'D', 'S', 'K', 'C'};
static const char HEAD_MAGIC[4] = {'D', 'S', 'K', 'H'};

struct ds4_kvchunk_store {
    int dfd;                        /* the KV directory */
    char *dir;                      /* its path, for messages */
    ds4_kvchunk *kc;
    uint64_t chunk_budget, head_budget;
    ds4_kvchunk_store_engine eng;
    void (*log)(void *ud, ds4_kvchunk_store_log_level level, const char *msg);
    void *log_ud;
};

/* ---- small helpers ---- */

static void ks_die(const char *msg) {
    fprintf(stderr, "ds4-kvchunk-store: %s\n", msg);
    exit(1);
}

static void *ks_xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) ks_die("out of memory");
    return p;
}

static void *ks_xrealloc(void *p, size_t n) {
    p = realloc(p, n ? n : 1);
    if (!p) ks_die("out of memory");
    return p;
}

static void ks_err(char *err, size_t err_len, const char *fmt, ...) {
    if (!err || !err_len) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_len, fmt, ap);
    va_end(ap);
}

static void ks_log(const ds4_kvchunk_store *st, ds4_kvchunk_store_log_level level,
                   const char *fmt, ...) {
    if (!st->log) return;
    char msg[MSG_CAP];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    st->log(st->log_ud, level, msg);
}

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

static bool add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) return false;
    *out = a + b;
    return true;
}

static bool all_zero(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (p[i]) return false;
    }
    return true;
}

static bool hash_eq(const ds4_kvchunk_hash *a, const ds4_kvchunk_hash *b) {
    return memcmp(a->b, b->b, sizeof(a->b)) == 0;
}

static bool cursor_eq(const ds4_kvchunk_cursor *a, const ds4_kvchunk_cursor *b) {
    return memcmp(a->b, b->b, sizeof(a->b)) == 0;
}

/* The core's cursor for a token position (Qwen: the cursor is the position). */
static ds4_kvchunk_cursor cursor_at(uint32_t pos) {
    ds4_kvchunk_cursor c;
    memset(&c, 0, sizeof(c));
    put32(c.b, pos);
    return c;
}

/* The minute-rounded clock of one operation (S4). */
static uint64_t op_clock(uint64_t now) {
    return now - now % 60;
}

static void sha256_prev(void *ud, const uint8_t prev[DS4_KVCHUNK_HASH_BYTES],
                        const uint8_t *bytes, size_t len,
                        uint8_t out[DS4_KVCHUNK_HASH_BYTES]) {
    (void)ud;
    ds4_sha256 c;
    ds4_sha256_init(&c);
    ds4_sha256_update(&c, prev, DS4_KVCHUNK_HASH_BYTES);
    ds4_sha256_update(&c, bytes, len);
    ds4_sha256_final(&c, out);
}

/* ---- names ---- */

static void hash_hex(const ds4_kvchunk_hash *h, char out[HEX_LEN + 1]) {
    static const char digits[] = "0123456789abcdef";
    for (int i = 0; i < DS4_KVCHUNK_HASH_BYTES; i++) {
        out[2 * i] = digits[h->b[i] >> 4];
        out[2 * i + 1] = digits[h->b[i] & 15];
    }
    out[HEX_LEN] = 0;
}

/* The first 16 hex digits, for messages. */
static const char *short_hex(const ds4_kvchunk_hash *h, char out[HEX_LEN + 1]) {
    hash_hex(h, out);
    out[16] = 0;
    return out;
}

static void file_name(const ds4_kvchunk_hash *h, bool head, bool tmp, char out[NAME_CAP]) {
    char hex[HEX_LEN + 1];
    hash_hex(h, hex);
    snprintf(out, NAME_CAP, "%s.%s%s", hex, head ? "kvh" : "kvc", tmp ? ".tmp" : "");
}

static int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

typedef enum { NAME_OTHER, NAME_CHUNK, NAME_HEAD, NAME_TEMP } name_kind;

/* Only names the store writes count: 64 lowercase hex digits, then .kvc or
 * .kvh, with .tmp for a temp file.  Everything else, .kv files included, is
 * not the store's (S1, S7). */
static name_kind classify(const char *name, ds4_kvchunk_hash *h) {
    for (int i = 0; i < DS4_KVCHUNK_HASH_BYTES; i++) {
        int hi = hex_digit(name[2 * i]);
        int lo = hi < 0 ? -1 : hex_digit(name[2 * i + 1]);
        if (lo < 0) return NAME_OTHER;
        h->b[i] = (uint8_t)(hi << 4 | lo);
    }
    const char *ext = name + HEX_LEN;
    if (!strcmp(ext, ".kvc")) return NAME_CHUNK;
    if (!strcmp(ext, ".kvh")) return NAME_HEAD;
    if (!strcmp(ext, ".kvc.tmp") || !strcmp(ext, ".kvh.tmp")) return NAME_TEMP;
    return NAME_OTHER;
}

/* ---- headers ---- */

typedef struct {
    ds4_kvchunk_chunk c;            /* hash, bytes and last_use are not here */
    uint64_t rows_bytes, tool_bytes;
    uint64_t declared;              /* the file size the header gives */
} chunk_hdr;

typedef struct {
    ds4_kvchunk_cursor cursor;
    uint64_t head_bytes;
    uint64_t declared;
} head_hdr;

typedef enum { HDR_OK, HDR_FOREIGN, HDR_BAD } hdr_kind;

static bool chunk_size(uint32_t start, uint32_t end, uint64_t rows, uint64_t tool,
                       uint64_t *out) {
    uint64_t n = CHUNK_HDR + 4ull * (end - start);
    return add_u64(n, rows, &n) && add_u64(n, tool, out);
}

static void chunk_hdr_encode(uint8_t b[CHUNK_HDR], const chunk_hdr *h) {
    memset(b, 0, CHUNK_HDR);
    memcpy(b, CHUNK_MAGIC, 4);
    b[4] = FORMAT_VERSION;
    b[5] = h->c.has_text_key ? FLAG_TEXT_KEY : 0;
    put32(b + 8, h->c.start);
    put32(b + 12, h->c.end);
    memcpy(b + 16, h->c.start_cursor.b, DS4_KVCHUNK_CURSOR_BYTES);
    memcpy(b + 32, h->c.end_cursor.b, DS4_KVCHUNK_CURSOR_BYTES);
    memcpy(b + 48, h->c.parent.b, DS4_KVCHUNK_HASH_BYTES);
    put64(b + 80, h->c.text_len);
    memcpy(b + 88, h->c.text_hash.b, DS4_KVCHUNK_HASH_BYTES);
    put64(b + 120, h->rows_bytes);
    put64(b + 128, h->tool_bytes);
}

/* n is how many bytes of the header the file had. */
static hdr_kind chunk_hdr_parse(const uint8_t *b, size_t n, chunk_hdr *h) {
    memset(h, 0, sizeof(*h));
    if (n < 5 || memcmp(b, CHUNK_MAGIC, 4) != 0) return HDR_BAD;
    if (b[4] != FORMAT_VERSION) return HDR_FOREIGN;
    if (n < CHUNK_HDR) return HDR_BAD;
    if ((b[5] & ~FLAG_TEXT_KEY) || b[6] || b[7]) return HDR_BAD;
    h->c.start = get32(b + 8);
    h->c.end = get32(b + 12);
    if (h->c.end <= h->c.start) return HDR_BAD;
    memcpy(h->c.start_cursor.b, b + 16, DS4_KVCHUNK_CURSOR_BYTES);
    memcpy(h->c.end_cursor.b, b + 32, DS4_KVCHUNK_CURSOR_BYTES);
    memcpy(h->c.parent.b, b + 48, DS4_KVCHUNK_HASH_BYTES);
    h->c.has_text_key = (b[5] & FLAG_TEXT_KEY) != 0;
    h->c.text_len = get64(b + 80);
    memcpy(h->c.text_hash.b, b + 88, DS4_KVCHUNK_HASH_BYTES);
    h->rows_bytes = get64(b + 120);
    h->tool_bytes = get64(b + 128);
    if (!h->c.has_text_key &&
        (h->c.text_len || h->tool_bytes || !all_zero(b + 88, DS4_KVCHUNK_HASH_BYTES))) {
        return HDR_BAD;
    }
    if (!chunk_size(h->c.start, h->c.end, h->rows_bytes, h->tool_bytes, &h->declared)) {
        return HDR_BAD;
    }
    return HDR_OK;
}

static void head_hdr_encode(uint8_t b[HEAD_HDR], const head_hdr *h) {
    memset(b, 0, HEAD_HDR);
    memcpy(b, HEAD_MAGIC, 4);
    b[4] = FORMAT_VERSION;
    memcpy(b + 8, h->cursor.b, DS4_KVCHUNK_CURSOR_BYTES);
    put64(b + 24, h->head_bytes);
}

static hdr_kind head_hdr_parse(const uint8_t *b, size_t n, head_hdr *h) {
    memset(h, 0, sizeof(*h));
    if (n < 5 || memcmp(b, HEAD_MAGIC, 4) != 0) return HDR_BAD;
    if (b[4] != FORMAT_VERSION) return HDR_FOREIGN;
    if (n < HEAD_HDR || !all_zero(b + 5, 3)) return HDR_BAD;
    memcpy(h->cursor.b, b + 8, DS4_KVCHUNK_CURSOR_BYTES);
    h->head_bytes = get64(b + 24);
    if (!add_u64(HEAD_HDR, h->head_bytes, &h->declared)) return HDR_BAD;
    return HDR_OK;
}

/* The header names the indexed chunk: same content fields and size. */
static bool chunk_matches(const chunk_hdr *h, const ds4_kvchunk_chunk *c) {
    return hash_eq(&h->c.parent, &c->parent) && h->c.start == c->start &&
           h->c.end == c->end && cursor_eq(&h->c.start_cursor, &c->start_cursor) &&
           cursor_eq(&h->c.end_cursor, &c->end_cursor) &&
           h->c.has_text_key == c->has_text_key && h->c.text_len == c->text_len &&
           hash_eq(&h->c.text_hash, &c->text_hash) && h->declared == c->bytes;
}

/* ---- file access ---- */

static FILE *open_read(const ds4_kvchunk_store *st, const char *name, struct stat *sb) {
    int fd = openat(st->dfd, name, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;
    FILE *fp = NULL;
    if (fstat(fd, sb) == 0) fp = fdopen(fd, "rb");
    if (!fp) {
        int e = errno;
        close(fd);
        errno = e;
    }
    return fp;
}

static uint64_t mtime_of(const struct stat *sb) {
    return sb->st_mtim.tv_sec > 0 ? (uint64_t)sb->st_mtim.tv_sec : 0;
}

static bool seek_to(FILE *fp, uint64_t off) {
    return off <= INT64_MAX && fseeko(fp, (off_t)off, SEEK_SET) == 0;
}

/* Delete a file of the store.  A missing file counts as deleted. */
static void unlink_name(const ds4_kvchunk_store *st, const char *name) {
    if (unlinkat(st->dfd, name, 0) == 0 || errno == ENOENT) return;
    ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING, "kvchunk: %s: cannot delete %s: %s",
           st->dir, name, strerror(errno));
}

/* The head leaves the disk and the index. */
static void drop_head(ds4_kvchunk_store *st, const ds4_kvchunk_hash *h) {
    char name[NAME_CAP];
    file_name(h, true, false, name);
    unlink_name(st, name);
    ds4_kvchunk_clear_head(st->kc, h);
}

/* The chunk and its head leave the disk and the index.  The entry leaves the
 * index even when a delete fails, so no lookup uses it again; the next scan
 * finds such a file. */
static void drop_chunk(ds4_kvchunk_store *st, const ds4_kvchunk_hash *h) {
    char name[NAME_CAP];
    file_name(h, true, false, name);
    unlink_name(st, name);
    file_name(h, false, false, name);
    unlink_name(st, name);
    ds4_kvchunk_remove(st->kc, h);
}

static bool write_ids(FILE *fp, const int *ids, uint32_t n) {
    uint8_t buf[4 * IO_IDS];
    for (uint32_t i = 0; i < n;) {
        uint32_t k = n - i < IO_IDS ? n - i : IO_IDS;
        for (uint32_t j = 0; j < k; j++) put32(buf + 4 * j, (uint32_t)ids[i + j]);
        if (fwrite(buf, 4, k, fp) != k) return false;
        i += k;
    }
    return true;
}

static bool read_ids(FILE *fp, int *ids, uint32_t n) {
    uint8_t buf[4 * IO_IDS];
    for (uint32_t i = 0; i < n;) {
        uint32_t k = n - i < IO_IDS ? n - i : IO_IDS;
        if (fread(buf, 4, k, fp) != k) return false;
        for (uint32_t j = 0; j < k; j++) ids[i + j] = (int)get32(buf + 4 * j);
        i += k;
    }
    return true;
}

/* ---- writes (S3) ---- */

typedef struct {
    FILE *fp;
    char tmp[NAME_CAP], final[NAME_CAP];
} out_file;

static bool out_open(const ds4_kvchunk_store *st, const ds4_kvchunk_hash *h, bool head,
                     out_file *o, char *err, size_t err_len) {
    file_name(h, head, true, o->tmp);
    file_name(h, head, false, o->final);
    int fd = openat(st->dfd, o->tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    o->fp = fd < 0 ? NULL : fdopen(fd, "wb");
    if (o->fp) return true;
    ks_err(err, err_len, "create %s/%s: %s", st->dir, o->tmp, strerror(errno));
    if (fd >= 0) close(fd);
    unlink_name(st, o->tmp);
    return false;
}

static void out_abort(const ds4_kvchunk_store *st, out_file *o) {
    if (o->fp) fclose(o->fp);
    o->fp = NULL;
    unlink_name(st, o->tmp);
}

/* Flush, check the size, set the mtime, close and rename.  On any failure
 * the temp file is deleted and nothing is renamed. */
static bool out_finish(const ds4_kvchunk_store *st, out_file *o, uint64_t size,
                       uint64_t mtime, char *err, size_t err_len) {
    if (fflush(o->fp) != 0 || ferror(o->fp)) {
        ks_err(err, err_len, "write %s/%s: %s", st->dir, o->tmp, strerror(errno));
        out_abort(st, o);
        return false;
    }
    off_t at = ftello(o->fp);
    if (at < 0 || (uint64_t)at != size) {
        ks_err(err, err_len, "write %s/%s: %lld bytes written, the header gives %llu",
               st->dir, o->tmp, (long long)at, (unsigned long long)size);
        out_abort(st, o);
        return false;
    }
    struct timespec ts[2];
    ts[0].tv_sec = 0;
    ts[0].tv_nsec = UTIME_OMIT;
    ts[1].tv_sec = (time_t)mtime;
    ts[1].tv_nsec = 0;
    if (futimens(fileno(o->fp), ts) != 0) {
        ks_err(err, err_len, "set mtime of %s/%s: %s", st->dir, o->tmp, strerror(errno));
        out_abort(st, o);
        return false;
    }
    int rc = fclose(o->fp);
    o->fp = NULL;
    if (rc != 0) {
        ks_err(err, err_len, "close %s/%s: %s", st->dir, o->tmp, strerror(errno));
        unlink_name(st, o->tmp);
        return false;
    }
    if (renameat(st->dfd, o->tmp, st->dfd, o->final) != 0) {
        ks_err(err, err_len, "rename %s/%s: %s", st->dir, o->tmp, strerror(errno));
        unlink_name(st, o->tmp);
        return false;
    }
    return true;
}

static bool write_chunk(const ds4_kvchunk_store *st, const ds4_kvchunk_store_save_args *a,
                        const ds4_kvchunk_hash *hash, const chunk_hdr *h,
                        uint64_t mtime, char *err, size_t err_len) {
    out_file o;
    if (!out_open(st, hash, false, &o, err, err_len)) return false;
    uint8_t b[CHUNK_HDR];
    chunk_hdr_encode(b, h);
    bool ok = fwrite(b, 1, CHUNK_HDR, o.fp) == CHUNK_HDR &&
              write_ids(o.fp, a->tokens + h->c.start, h->c.end - h->c.start);
    if (!ok) {
        ks_err(err, err_len, "write %s/%s: %s", st->dir, o.tmp, strerror(errno));
    } else if (st->eng.save_rows(a->session, o.fp, h->c.start, h->c.end, err, err_len) != 0) {
        ok = false;
    } else if (h->tool_bytes &&
               fwrite(a->tool_map, 1, (size_t)h->tool_bytes, o.fp) != h->tool_bytes) {
        ks_err(err, err_len, "write %s/%s: %s", st->dir, o.tmp, strerror(errno));
        ok = false;
    }
    if (!ok) {
        out_abort(st, &o);
        return false;
    }
    return out_finish(st, &o, h->declared, mtime, err, err_len);
}

static bool write_head(const ds4_kvchunk_store *st, void *session,
                       const ds4_kvchunk_hash *hash, const head_hdr *h,
                       uint64_t mtime, char *err, size_t err_len) {
    out_file o;
    if (!out_open(st, hash, true, &o, err, err_len)) return false;
    uint8_t b[HEAD_HDR];
    head_hdr_encode(b, h);
    if (fwrite(b, 1, HEAD_HDR, o.fp) != HEAD_HDR) {
        ks_err(err, err_len, "write %s/%s: %s", st->dir, o.tmp, strerror(errno));
        out_abort(st, &o);
        return false;
    }
    if (st->eng.save_head(session, o.fp, err, err_len) != 0) {
        out_abort(st, &o);
        return false;
    }
    return out_finish(st, &o, h->declared, mtime, err, err_len);
}

/* ---- scan (S1, S2) ---- */

typedef struct {
    ds4_kvchunk_hash *v;
    size_t n, cap;
} hash_list;

static void hash_list_push(hash_list *l, const ds4_kvchunk_hash *h) {
    if (l->n == l->cap) {
        l->cap = l->cap ? 2 * l->cap : 64;
        l->v = ks_xrealloc(l->v, l->cap * sizeof(*l->v));
    }
    l->v[l->n++] = *h;
}

/* One chunk file into the index.  false: the file was deleted. */
static bool scan_chunk(ds4_kvchunk_store *st, const ds4_kvchunk_hash *h) {
    char name[NAME_CAP], msg[MSG_CAP];
    file_name(h, false, false, name);
    struct stat sb;
    FILE *fp = open_read(st, name, &sb);
    if (!fp) {
        ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING, "kvchunk: %s: cannot open %s: %s",
               st->dir, name, strerror(errno));
        return true;
    }
    uint8_t b[CHUNK_HDR];
    size_t n = fread(b, 1, sizeof(b), fp);
    fclose(fp);
    chunk_hdr hd;
    hdr_kind kind = chunk_hdr_parse(b, n, &hd);
    ds4_kvchunk_chunk c;
    uint64_t declared = (uint64_t)sb.st_size;
    if (kind == HDR_BAD) {
        snprintf(msg, sizeof(msg), "bad or short header");
    } else {
        if (kind == HDR_FOREIGN) {
            memset(&c, 0, sizeof(c));
            c.foreign = true;
        } else {
            c = hd.c;
            declared = hd.declared;
        }
        c.hash = *h;
        c.bytes = (uint64_t)sb.st_size;
        c.last_use = mtime_of(&sb);
        if (ds4_kvchunk_add(st->kc, &c, declared, msg, sizeof(msg)) == DS4_KVCHUNK_OK) {
            return true;
        }
    }
    ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING, "kvchunk: %s: deleted %s: %s",
           st->dir, name, msg);
    unlink_name(st, name);
    return false;
}

/* One head file into the index.  false: the file was deleted. */
static bool scan_head(ds4_kvchunk_store *st, const ds4_kvchunk_hash *h) {
    char name[NAME_CAP], msg[MSG_CAP];
    file_name(h, true, false, name);
    struct stat sb;
    FILE *fp = open_read(st, name, &sb);
    if (!fp) {
        ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING, "kvchunk: %s: cannot open %s: %s",
               st->dir, name, strerror(errno));
        return true;
    }
    uint8_t b[HEAD_HDR];
    size_t n = fread(b, 1, sizeof(b), fp);
    fclose(fp);
    head_hdr hh;
    hdr_kind kind = head_hdr_parse(b, n, &hh);
    ds4_kvchunk_entry e;
    bool have = ds4_kvchunk_get(st->kc, h, &e);
    if (kind == HDR_BAD) {
        snprintf(msg, sizeof(msg), "bad or short header");
    } else if (kind == HDR_OK && have && !e.chunk.foreign &&
               !cursor_eq(&hh.cursor, &e.chunk.end_cursor)) {
        snprintf(msg, sizeof(msg), "its cursor is not its chunk's end cursor");
    } else {
        ds4_kvchunk_head hd;
        hd.present = true;
        hd.foreign = kind == HDR_FOREIGN;
        hd.bytes = (uint64_t)sb.st_size;
        hd.last_use = mtime_of(&sb);
        uint64_t declared = hd.foreign ? hd.bytes : hh.declared;
        if (ds4_kvchunk_set_head(st->kc, h, &hd, declared, msg, sizeof(msg)) ==
            DS4_KVCHUNK_OK) {
            return true;
        }
    }
    ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING, "kvchunk: %s: deleted %s: %s",
           st->dir, name, msg);
    unlink_name(st, name);
    return false;
}

/* Every chunk file first, then every head file, so a head finds its chunk. */
static bool scan(ds4_kvchunk_store *st, char *err, size_t err_len) {
    int fd = openat(st->dfd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    DIR *d = fd < 0 ? NULL : fdopendir(fd);
    if (!d) {
        ks_err(err, err_len, "list %s: %s", st->dir, strerror(errno));
        if (fd >= 0) close(fd);
        return false;
    }
    hash_list chunks = {0}, heads = {0};
    size_t temps = 0, dropped = 0;
    for (;;) {
        errno = 0;
        struct dirent *de = readdir(d);
        if (!de) break;
        ds4_kvchunk_hash h;
        switch (classify(de->d_name, &h)) {
        case NAME_CHUNK: hash_list_push(&chunks, &h); break;
        case NAME_HEAD: hash_list_push(&heads, &h); break;
        case NAME_TEMP:
            unlink_name(st, de->d_name);
            temps++;
            break;
        case NAME_OTHER: break;
        }
    }
    if (errno) {
        /* A partial scan is a valid index (rule 8); the rest is not counted. */
        ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING, "kvchunk: %s: listing stopped: %s",
               st->dir, strerror(errno));
    }
    closedir(d);
    for (size_t i = 0; i < chunks.n; i++) dropped += !scan_chunk(st, &chunks.v[i]);
    for (size_t i = 0; i < heads.n; i++) dropped += !scan_head(st, &heads.v[i]);
    free(chunks.v);
    free(heads.v);
    ds4_kvchunk_stats s;
    ds4_kvchunk_stats_get(st->kc, &s);
    ks_log(st, DS4_KVCHUNK_STORE_LOG_INFO,
           "kvchunk: %s: %zu chunks (%zu foreign), %zu heads, %llu + %llu bytes; "
           "deleted %zu temp and %zu bad files",
           st->dir, s.entries, s.foreign, s.heads, (unsigned long long)s.chunk_bytes,
           (unsigned long long)s.head_bytes, temps, dropped);
    return true;
}

/* ---- open, close ---- */

static bool engine_complete(const ds4_kvchunk_store_engine *e) {
    return e->rows_bytes && e->head_bytes && e->row_bytes_per_token && e->cursor &&
           e->save_rows && e->save_head && e->load_begin && e->load_rows && e->load_head;
}

ds4_kvchunk_store *ds4_kvchunk_store_open(const ds4_kvchunk_store_config *cfg,
                                          char *err, size_t err_len) {
    if (!cfg || !cfg->dir || !engine_complete(&cfg->engine)) {
        ks_err(err, err_len, "kvchunk store: a directory and every engine call are needed");
        return NULL;
    }
    int dfd = open(cfg->dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0 && errno == ENOENT) {
        if (mkdir(cfg->dir, 0700) == 0 || errno == EEXIST) {
            dfd = open(cfg->dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        }
    }
    if (dfd < 0) {
        ks_err(err, err_len, "open %s: %s", cfg->dir, strerror(errno));
        return NULL;
    }
    ds4_kvchunk_store *st = ks_xmalloc(sizeof(*st));
    memset(st, 0, sizeof(*st));
    st->dfd = dfd;
    size_t dl = strlen(cfg->dir);
    st->dir = ks_xmalloc(dl + 1);
    memcpy(st->dir, cfg->dir, dl + 1);
    st->kc = ds4_kvchunk_new(&cfg->root, sha256_prev, NULL);
    st->chunk_budget = cfg->chunk_budget;
    st->head_budget = cfg->head_budget;
    st->eng = cfg->engine;
    st->log = cfg->log;
    st->log_ud = cfg->log_ud;
    if (!scan(st, err, err_len)) {
        ds4_kvchunk_store_close(st);
        return NULL;
    }
    return st;
}

void ds4_kvchunk_store_close(ds4_kvchunk_store *st) {
    if (!st) return;
    ds4_kvchunk_free(st->kc);
    close(st->dfd);
    free(st->dir);
    free(st);
}

const ds4_kvchunk *ds4_kvchunk_store_index(const ds4_kvchunk_store *st) {
    return st->kc;
}

/* ---- touch (S4) and reclaim (S6) ---- */

/* Perform a touch plan in order, stop at the first failure, and report the
 * prefix to the core.  A file found missing leaves the index. */
static bool touch_all(ds4_kvchunk_store *st, const ds4_kvchunk_touch_list *tl,
                      char *err, size_t err_len) {
    struct timespec ts[2];
    ts[0].tv_sec = 0;
    ts[0].tv_nsec = UTIME_OMIT;
    ts[1].tv_sec = (time_t)tl->clock;
    ts[1].tv_nsec = 0;
    char name[NAME_CAP];
    size_t i = 0;
    int e = 0;
    for (; i < tl->n; i++) {
        file_name(&tl->item[i].hash, tl->item[i].head, false, name);
        if (utimensat(st->dfd, name, ts, 0) != 0) {
            e = errno;
            break;
        }
    }
    if (ds4_kvchunk_touch_applied(st->kc, tl, i) != DS4_KVCHUNK_OK) {
        ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING,
               "kvchunk: %s: the index lost an entry of a touch plan", st->dir);
    }
    if (i == tl->n) return true;
    ks_err(err, err_len, "touch %s/%s: %s", st->dir, name, strerror(e));
    if (e == ENOENT) {
        ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING, "kvchunk: %s: %s is gone", st->dir, name);
        if (tl->item[i].head) drop_head(st, &tl->item[i].hash);
        else drop_chunk(st, &tl->item[i].hash);
    }
    return false;
}

static void reclaim(ds4_kvchunk_store *st, const ds4_kvchunk_save_plan *sp,
                    uint64_t incoming_chunk, uint64_t incoming_head,
                    const ds4_kvchunk_store_save_args *a, bool *chunks_fit,
                    bool *heads_fit, size_t *n_victims) {
    ds4_kvchunk_budget b = {st->chunk_budget, st->head_budget, incoming_chunk, incoming_head};
    ds4_kvchunk_reclaim r;
    ds4_kvchunk_plan_reclaim(st->kc, &b, a->live, a->n_live, sp, &r);
    if (r.stranded) {
        ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING,
               "kvchunk: %s: %zu reclaim victims have a child (rule 6 broken on disk)",
               st->dir, r.stranded);
    }
    for (size_t i = 0; i < r.n; i++) {
        if (r.v[i].chunk) drop_chunk(st, &r.v[i].hash);
        else drop_head(st, &r.v[i].hash);
    }
    if (r.n) {
        ks_log(st, DS4_KVCHUNK_STORE_LOG_INFO, "kvchunk: %s: reclaimed %zu files", st->dir, r.n);
    }
    *chunks_fit = r.chunks_fit;
    *heads_fit = r.heads_fit;
    *n_victims = r.n;
    ds4_kvchunk_reclaim_free(&r);
}

/* ---- save ---- */

static void text_hash(const char *text, size_t len, ds4_kvchunk_hash *out) {
    ds4_sha256 c;
    ds4_sha256_init(&c);
    ds4_sha256_update(&c, text, len);
    ds4_sha256_final(&c, out->b);
}

/* After a rename whose commit failed: index the file as the scan would, or
 * delete it, so no file is left outside the index. */
static void index_orphan_chunk(ds4_kvchunk_store *st, const ds4_kvchunk_hash *hash,
                               const chunk_hdr *h, uint64_t mtime) {
    ds4_kvchunk_chunk c = h->c;
    c.hash = *hash;
    c.bytes = h->declared;
    c.last_use = mtime;
    if (ds4_kvchunk_add(st->kc, &c, h->declared, NULL, 0) == DS4_KVCHUNK_OK) return;
    char name[NAME_CAP];
    file_name(hash, false, false, name);
    unlink_name(st, name);
}

/* The head after its chunk: a failure is logged, and the save stands. */
static void save_head(ds4_kvchunk_store *st, const ds4_kvchunk_store_save_args *a,
                      const ds4_kvchunk_save_plan *sp, uint64_t head_bytes,
                      uint64_t mtime, ds4_kvchunk_store_save_result *out) {
    char msg[MSG_CAP], hx[HEX_LEN + 1];
    head_hdr h;
    h.cursor = cursor_at(sp->end);
    h.head_bytes = head_bytes;
    h.declared = HEAD_HDR + head_bytes;
    if (!write_head(st, a->session, &sp->hash, &h, mtime, msg, sizeof(msg))) {
        ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING, "kvchunk: %s: head %s at %u not saved: %s",
               st->dir, short_hex(&sp->hash, hx), sp->end, msg);
        return;
    }
    ds4_kvchunk_head hd = {true, false, h.declared, mtime};
    if (ds4_kvchunk_set_head(st->kc, &sp->hash, &hd, h.declared, msg, sizeof(msg)) !=
        DS4_KVCHUNK_OK) {
        ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING, "kvchunk: %s: head %s deleted: %s",
               st->dir, short_hex(&sp->hash, hx), msg);
        char name[NAME_CAP];
        file_name(&sp->hash, true, false, name);
        unlink_name(st, name);
        return;
    }
    out->head_written = true;
    out->head_bytes_written = h.declared;
}

bool ds4_kvchunk_store_save(ds4_kvchunk_store *st,
                            const ds4_kvchunk_store_save_args *a,
                            ds4_kvchunk_store_save_result *out,
                            char *err, size_t err_len) {
    memset(out, 0, sizeof(*out));
    if (!a->chain || (!a->tokens && a->n_tokens) || (!a->text && a->text_len) ||
        (!a->text && a->tool_map_len) || (!a->tool_map && a->tool_map_len) ||
        (!a->live && a->n_live)) {
        ks_err(err, err_len, "kvchunk save: a chain, the tokens, and a text for any "
               "tool map are needed");
        return false;
    }
    ds4_kvchunk_save_plan sp;
    if (ds4_kvchunk_plan_save(st->kc, a->chain, a->tokens, a->n_tokens, a->pos, &sp,
                              err, err_len) != DS4_KVCHUNK_OK) {
        return false;
    }
    out->kind = sp.kind;
    out->start = sp.start;
    out->end = sp.end;

    /* What the engine can write now. */
    uint32_t cur = 0;
    bool have_cur = st->eng.cursor(a->session, &cur) == 0;
    chunk_hdr h;
    memset(&h, 0, sizeof(h));
    if (sp.kind == DS4_KVCHUNK_SAVE_NEW) {
        if (!have_cur || cur < sp.end) {
            ks_err(err, err_len, "kvchunk save: the session cannot save rows up to %u",
                   sp.end);
            return false;
        }
        h.rows_bytes = st->eng.rows_bytes(a->session, sp.start, sp.end);
        h.c.parent = sp.parent;
        h.c.start = sp.start;
        h.c.end = sp.end;
        h.c.start_cursor = cursor_at(sp.start);
        h.c.end_cursor = cursor_at(sp.end);
        h.c.has_text_key = a->text != NULL;
        if (a->text) {
            h.c.text_len = a->text_len;
            text_hash(a->text, a->text_len, &h.c.text_hash);
            h.tool_bytes = a->tool_map_len;
        }
        if (h.rows_bytes == 0 ||
            !chunk_size(sp.start, sp.end, h.rows_bytes, h.tool_bytes, &h.declared)) {
            ks_err(err, err_len, "kvchunk save: the engine gives no rows size for [%u, %u)",
                   sp.start, sp.end);
            return false;
        }
    }
    uint64_t head_bytes = have_cur && cur == sp.end ? st->eng.head_bytes(a->session) : 0;
    bool want = head_bytes &&
                ds4_kvchunk_want_head(st->kc, &sp, a->trigger, head_bytes,
                                      st->eng.row_bytes_per_token(a->session));

    /* Room first (S6), then the touches (S4), then the files (S3). */
    uint64_t inc_chunk = sp.kind == DS4_KVCHUNK_SAVE_NEW ? h.declared : 0;
    uint64_t inc_head = want ? HEAD_HDR + head_bytes : 0;
    bool chunks_fit = true, heads_fit = true;
    if (inc_chunk || inc_head) {
        reclaim(st, &sp, inc_chunk, inc_head, a, &chunks_fit, &heads_fit, &out->files_deleted);
    }
    if (inc_chunk && !chunks_fit) {
        ks_err(err, err_len, "kvchunk save: no room for %llu bytes of [%u, %u) in a "
               "budget of %llu", (unsigned long long)inc_chunk, sp.start, sp.end,
               (unsigned long long)st->chunk_budget);
        return false;
    }
    ds4_kvchunk_touch_list tl;
    ds4_kvchunk_status s = ds4_kvchunk_plan_touch_save(st->kc, &sp, op_clock(a->now), &tl);
    bool touched = s == DS4_KVCHUNK_OK && touch_all(st, &tl, err, err_len);
    if (s != DS4_KVCHUNK_OK) {
        ks_err(err, err_len, "kvchunk save: touch plan: %s", ds4_kvchunk_status_name(s));
    }
    uint64_t mtime = tl.clock;
    ds4_kvchunk_touch_list_free(&tl);
    if (!touched) return false;

    if (sp.kind == DS4_KVCHUNK_SAVE_NEW) {
        if (!write_chunk(st, a, &sp.hash, &h, mtime, err, err_len)) return false;
        ds4_kvchunk_chunk_facts f;
        f.start_cursor = h.c.start_cursor;
        f.end_cursor = h.c.end_cursor;
        f.has_text_key = h.c.has_text_key;
        f.text_len = h.c.text_len;
        f.text_hash = h.c.text_hash;
        f.bytes = h.declared;
        if (ds4_kvchunk_commit_save(st->kc, a->chain, a->tokens, a->n_tokens, &sp, &f,
                                    mtime, err, err_len) != DS4_KVCHUNK_OK) {
            index_orphan_chunk(st, &sp.hash, &h, mtime);
            return false;
        }
        out->chunk_written = true;
        out->chunk_bytes_written = h.declared;
    } else if (ds4_kvchunk_commit_save(st->kc, a->chain, a->tokens, a->n_tokens, &sp, NULL,
                                       mtime, err, err_len) != DS4_KVCHUNK_OK) {
        return false;
    }
    if (want && heads_fit) save_head(st, a, &sp, head_bytes, mtime, out);
    return true;
}

/* ---- load (S5) ---- */

/* The digests of the request text at every text length the index knows:
 * one SHA-256 pass, finalized on a copy at each length.  No text, no keys. */
static ds4_kvchunk_text_key *text_keys(const ds4_kvchunk_store *st, const char *text,
                                       size_t len, size_t *n_out) {
    size_t n = 0;
    uint64_t *lens = text ? ds4_kvchunk_key_lengths(st->kc, len, &n) : NULL;
    ds4_kvchunk_text_key *keys = ks_xmalloc(n * sizeof(*keys));
    ds4_sha256 c;
    ds4_sha256_init(&c);
    uint64_t at = 0;
    for (size_t i = 0; i < n; i++) {
        ds4_sha256_update(&c, text + at, (size_t)(lens[i] - at));
        at = lens[i];
        ds4_sha256 fin = c;
        ds4_sha256_final(&fin, keys[i].digest.b);
        keys[i].text_len = lens[i];
    }
    free(lens);
    *n_out = n;
    return keys;
}

typedef enum {
    TRY_OK,
    TRY_FILE,     /* a file failed its checks or is gone; it left the disk
                   * and the index */
    TRY_OPEN,     /* a file exists but cannot be opened; it stays, and this
                   * load does not use it again */
    TRY_ENGINE,   /* the engine failed; stop */
} try_outcome;

/* One file of the store: a chunk, or the head of that chunk. */
typedef struct {
    ds4_kvchunk_hash hash;
    bool head;
} file_ref;

/* An open error is not a check of the content (S5).  A file that is gone
 * leaves the index; any other error keeps the file for a later load. */
static try_outcome open_failed(ds4_kvchunk_store *st, const char *name, int e,
                               char *err, size_t err_len) {
    ks_err(err, err_len, "open %s/%s: %s", st->dir, name, strerror(e));
    return e == ENOENT ? TRY_FILE : TRY_OPEN;
}

/* Read chunk h: its header must match the index and its ids must give its
 * name.  The ids go to ids[start, end).  With tool, also the tool map. */
static try_outcome read_chunk(ds4_kvchunk_store *st, const ds4_kvchunk_hash *hash, int *ids,
                              chunk_hdr *h, uint8_t **tool, char *err, size_t err_len) {
    char name[NAME_CAP];
    file_name(hash, false, false, name);
    ds4_kvchunk_entry e;
    if (!ds4_kvchunk_get(st->kc, hash, &e) || e.chunk.foreign) {
        ks_err(err, err_len, "%s/%s is not a readable index entry", st->dir, name);
        return TRY_FILE;
    }
    struct stat sb;
    FILE *fp = open_read(st, name, &sb);
    if (!fp) return open_failed(st, name, errno, err, err_len);
    uint8_t b[CHUNK_HDR];
    size_t n = fread(b, 1, sizeof(b), fp);
    bool ok = chunk_hdr_parse(b, n, h) == HDR_OK && chunk_matches(h, &e.chunk) &&
              (uint64_t)sb.st_size == h->declared;
    if (!ok) {
        ks_err(err, err_len, "%s/%s: the header or size no longer matches the index",
               st->dir, name);
    } else if (!read_ids(fp, ids + h->c.start, h->c.end - h->c.start)) {
        ks_err(err, err_len, "%s/%s: the ids cannot be read", st->dir, name);
        ok = false;
    } else {
        ds4_kvchunk_hash x;
        ds4_kvchunk_token_hash(st->kc, &h->c.parent, ids + h->c.start,
                               h->c.end - h->c.start, &x);
        if (!hash_eq(&x, hash)) {
            ks_err(err, err_len, "%s/%s: the ids do not give the name", st->dir, name);
            ok = false;
        }
    }
    if (ok && tool && h->tool_bytes) {
        *tool = ks_xmalloc((size_t)h->tool_bytes);
        uint64_t off = CHUNK_HDR + 4ull * (h->c.end - h->c.start) + h->rows_bytes;
        if (!seek_to(fp, off) ||
            fread(*tool, 1, (size_t)h->tool_bytes, fp) != h->tool_bytes) {
            ks_err(err, err_len, "%s/%s: the tool map cannot be read", st->dir, name);
            free(*tool);
            *tool = NULL;
            ok = false;
        }
    }
    fclose(fp);
    return ok ? TRY_OK : TRY_FILE;
}

/* Check the head of h against the index and the chunk's end cursor. */
static try_outcome read_head_header(ds4_kvchunk_store *st, const ds4_kvchunk_hash *hash,
                                    head_hdr *h, char *err, size_t err_len) {
    char name[NAME_CAP];
    file_name(hash, true, false, name);
    ds4_kvchunk_entry e;
    if (!ds4_kvchunk_get(st->kc, hash, &e) || !e.head.present || e.head.foreign) {
        ks_err(err, err_len, "%s/%s is not a readable head", st->dir, name);
        return TRY_FILE;
    }
    struct stat sb;
    FILE *fp = open_read(st, name, &sb);
    if (!fp) return open_failed(st, name, errno, err, err_len);
    uint8_t b[HEAD_HDR];
    size_t n = fread(b, 1, sizeof(b), fp);
    fclose(fp);
    if (head_hdr_parse(b, n, h) != HDR_OK || !cursor_eq(&h->cursor, &e.chunk.end_cursor) ||
        h->declared != e.head.bytes || (uint64_t)sb.st_size != h->declared) {
        ks_err(err, err_len, "%s/%s: the header or size no longer matches the index",
               st->dir, name);
        return TRY_FILE;
    }
    return TRY_OK;
}

/* Hand the engine one blob of a file at off.  NULL: *why is TRY_FILE or
 * TRY_OPEN, as for open_failed. */
static FILE *open_at(ds4_kvchunk_store *st, const ds4_kvchunk_hash *hash, bool head,
                     uint64_t off, try_outcome *why, char *err, size_t err_len) {
    char name[NAME_CAP];
    file_name(hash, head, false, name);
    struct stat sb;
    FILE *fp = open_read(st, name, &sb);
    if (fp && seek_to(fp, off)) return fp;
    int e = errno;
    if (fp) fclose(fp);
    *why = open_failed(st, name, e, err, err_len);
    return NULL;
}

/* Act on a failed file: TRY_FILE drops it (and a chunk's head with it), and
 * TRY_OPEN names it in *unopened. */
static void file_failed(ds4_kvchunk_store *st, try_outcome r, const ds4_kvchunk_hash *hash,
                        bool head, file_ref *unopened) {
    if (r == TRY_FILE && head) drop_head(st, hash);
    if (r == TRY_FILE && !head) drop_chunk(st, hash);
    if (r == TRY_OPEN) {
        unopened->hash = *hash;
        unopened->head = head;
    }
}

/* Pass 1 reads and checks every file of the candidate: ids, tool map, head
 * header.  Pass 2 runs the engine: begin, rows of path[0, n_load), head. */
static try_outcome try_load(ds4_kvchunk_store *st, void *session,
                            const ds4_kvchunk_candidate *c, int *ids, uint8_t **tool,
                            uint64_t *tool_len, bool *begun, file_ref *unopened,
                            char *err, size_t err_len) {
    chunk_hdr *hs = ks_xmalloc(c->n_path * sizeof(*hs));
    try_outcome r = TRY_OK;
    for (size_t i = 0; i < c->n_path && r == TRY_OK; i++) {
        bool last = i + 1 == c->n_path;
        r = read_chunk(st, &c->path[i], ids, &hs[i], last ? tool : NULL, err, err_len);
        file_failed(st, r, &c->path[i], false, unopened);
    }
    head_hdr hh;
    memset(&hh, 0, sizeof(hh));
    if (r == TRY_OK && c->n_load) {
        const ds4_kvchunk_hash *hp = &c->path[c->n_load - 1];
        r = read_head_header(st, hp, &hh, err, err_len);
        file_failed(st, r, hp, true, unopened);
    }
    if (r == TRY_OK && c->n_load) {
        *begun = true;
        if (st->eng.load_begin(session, err, err_len) != 0) r = TRY_ENGINE;
    }
    /* The store checked each file's size and ids, so an engine failure is
     * taken as the engine's: no file is deleted for it. */
    for (size_t i = 0; r == TRY_OK && i < c->n_load; i++) {
        const chunk_hdr *h = &hs[i];
        FILE *fp = open_at(st, &c->path[i], false,
                           CHUNK_HDR + 4ull * (h->c.end - h->c.start), &r, err, err_len);
        if (!fp) {
            file_failed(st, r, &c->path[i], false, unopened);
        } else {
            if (st->eng.load_rows(session, fp, h->c.start, h->c.end, h->rows_bytes,
                                  err, err_len) != 0) {
                r = TRY_ENGINE;
            }
            fclose(fp);
        }
    }
    if (r == TRY_OK && c->n_load) {
        const ds4_kvchunk_hash *hp = &c->path[c->n_load - 1];
        FILE *fp = open_at(st, hp, true, HEAD_HDR, &r, err, err_len);
        if (!fp) {
            file_failed(st, r, hp, true, unopened);
        } else {
            if (st->eng.load_head(session, fp, hh.head_bytes, ids, c->head_end,
                                  err, err_len) != 0) {
                r = TRY_ENGINE;
            }
            fclose(fp);
        }
    }
    if (r == TRY_OK) *tool_len = hs[c->n_path - 1].tool_bytes;
    if (r != TRY_OK && *tool) {
        free(*tool);
        *tool = NULL;
    }
    free(hs);
    return r;
}

/* Whether candidate c reads one of the files f[0, n): a chunk on its path,
 * or the head it loads. */
static bool uses_any(const ds4_kvchunk_candidate *c, const file_ref *f, size_t n) {
    for (size_t k = 0; k < n; k++) {
        if (f[k].head) {
            if (c->n_load && hash_eq(&f[k].hash, &c->path[c->n_load - 1])) return true;
            continue;
        }
        for (size_t i = 0; i < c->n_path; i++) {
            if (hash_eq(&f[k].hash, &c->path[i])) return true;
        }
    }
    return false;
}

ds4_kvchunk_store_load_status ds4_kvchunk_store_load(ds4_kvchunk_store *st,
                                                     void *session,
                                                     ds4_kvchunk_chain *chain,
                                                     const char *text,
                                                     size_t text_len,
                                                     uint64_t now,
                                                     ds4_kvchunk_store_load_result *out,
                                                     char *err, size_t err_len) {
    memset(out, 0, sizeof(*out));
    char why[MSG_CAP] = "";
    size_t n_keys;
    ds4_kvchunk_text_key *keys = text_keys(st, text, text_len, &n_keys);
    bool begun = false;
    ds4_kvchunk_store_load_status result = DS4_KVCHUNK_STORE_MISS;
    char hx[HEX_LEN + 1];
    file_ref *skip = NULL;
    size_t n_skip = 0;
    /* Each failed file leaves the index or joins the skip list, so a new
     * lookup gives the next match without it, and the loop ends. */
    for (;;) {
        ds4_kvchunk_candidates cs;
        ds4_kvchunk_lookup(st->kc, keys, n_keys, &cs);
        size_t pick = 0;
        while (pick < cs.n && uses_any(&cs.c[pick], skip, n_skip)) pick++;
        if (pick == cs.n) {
            result = begun ? DS4_KVCHUNK_STORE_FAILED : DS4_KVCHUNK_STORE_MISS;
            ds4_kvchunk_candidates_free(&cs);
            break;
        }
        const ds4_kvchunk_candidate *c = &cs.c[pick];
        int *ids = ks_xmalloc((size_t)c->match_end * sizeof(*ids));
        uint8_t *tool = NULL;
        uint64_t tool_len = 0;
        file_ref unopened;
        memset(&unopened, 0, sizeof(unopened));
        try_outcome r = try_load(st, session, c, ids, &tool, &tool_len, &begun, &unopened,
                                 why, sizeof(why));
        if (r == TRY_FILE || r == TRY_OPEN) {
            ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING, "kvchunk: %s: match %s %s a file: %s",
                   st->dir, short_hex(&c->path[c->n_path - 1], hx),
                   r == TRY_FILE ? "dropped" : "skipped", why);
            if (r == TRY_FILE) out->files_dropped++;
            if (r == TRY_OPEN) {
                skip = ks_xrealloc(skip, (n_skip + 1) * sizeof(*skip));
                skip[n_skip++] = unopened;
            }
            free(ids);
            ds4_kvchunk_candidates_free(&cs);
            continue;
        }
        if (r == TRY_ENGINE) {
            ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING, "kvchunk: %s: match %s failed in the "
                   "engine: %s", st->dir, short_hex(&c->path[c->n_path - 1], hx), why);
            free(ids);
            ds4_kvchunk_candidates_free(&cs);
            result = DS4_KVCHUNK_STORE_FAILED;
            break;
        }
        if (ds4_kvchunk_chain_adopt(st->kc, chain, c, ids, c->match_end, why,
                                    sizeof(why)) !=
            DS4_KVCHUNK_OK) {
            free(ids);
            free(tool);
            ds4_kvchunk_candidates_free(&cs);
            result = DS4_KVCHUNK_STORE_FAILED;
            break;
        }
        ds4_kvchunk_touch_list tl;
        char msg[MSG_CAP] = "touch plan: the chain is not complete";
        if (ds4_kvchunk_plan_touch_load(st->kc, c, op_clock(now), &tl) != DS4_KVCHUNK_OK ||
            !touch_all(st, &tl, msg, sizeof(msg))) {
            /* The load stands; a touch that stopped keeps rule 6 (S4). */
            ks_log(st, DS4_KVCHUNK_STORE_LOG_WARNING, "kvchunk: %s: match %s not touched: %s",
                   st->dir, short_hex(&c->path[c->n_path - 1], hx), msg);
        }
        ds4_kvchunk_touch_list_free(&tl);
        out->tokens = ids;
        out->n_tokens = c->match_end;
        out->head_end = c->head_end;
        out->text_len = c->text_len;
        out->tool_map = tool;
        out->tool_map_len = (size_t)tool_len;
        ds4_kvchunk_candidates_free(&cs);
        result = DS4_KVCHUNK_STORE_HIT;
        break;
    }
    free(skip);
    free(keys);
    ks_err(err, err_len, "%s", why);
    return result;
}

void ds4_kvchunk_store_load_result_free(ds4_kvchunk_store_load_result *r) {
    if (!r) return;
    free(r->tokens);
    free(r->tool_map);
    memset(r, 0, sizeof(*r));
}
