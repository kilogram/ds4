/* Qwen3.8 state-split driver: tests 5-7 of docs/design/kv-chunk-store.md
 * and the round trip of its phase 1 engine split.
 *
 * The chunk store assumes that a Qwen3.8 session payload splits into ROW
 * data (one record per token, append-only) and a fixed-size HEAD that a load
 * plus a replay of the missing tokens rebuilds.  T5-T7 check both claims on
 * a real model through the full-payload session API (sync, the server's
 * greedy MTP decode, argmax, eval, save_payload, load_payload).  RT checks
 * the engine's row and head blobs (ds4_session_save_rows and the rest).
 *
 *   T5  rows are append-only.  Sync N0 tokens, save A.  Decode M tokens with
 *       the server's speculative loop, save B.  Every ROW region of A must
 *       be byte-equal to the first rows of B.  Exit 1 on a difference.
 *   T6  head + replay.  Fresh session: load A, sync B's tokens, save C.
 *       Compare B and C, and 64 greedy tokens (plain eval, no MTP) from each.
 *       PASS only when byte-equal, else INFO with the size of the difference.
 *   T7  a prefill boundary changes nothing.  S1 syncs N1 tokens in one call
 *       (P1).  S2 syncs with cuts at odd positions (P2).  S3 cuts on prefill
 *       chunk multiples (P3).  P1 vs P2 and P1 vs P3 as in T6.
 *   RT  the split round trip.  S1 syncs to a (odd, inside the N0 prefill) and
 *       saves rows [0,a) and head(a); it syncs N0, MTP-decodes to n (as T5)
 *       and saves the full payload F1, rows [0,a) [a,b) [b,n) (b odd, inside
 *       the decode) and head(n).  Each blob is as long as its *_bytes().
 *       S2 loads the three row blobs and head(n) and saves F2: every non-MTP
 *       region must equal F1's, and F2 has no MTP rows.  Rows [0,a) are the
 *       same bytes at a and at n.  Bad loads (short blob, wrong range, out of
 *       order, wrong token count, head of another position, no begin) must
 *       fail and leave S2 invalid.  Reported, not judged: 64 greedy tokens
 *       from F1 and from S2, and F1 against S3 = rows [0,a) + head(a) + a
 *       sync to n.  Exit 1 when any RT check fails.
 *
 * --only T5,T6,T7,RT runs a subset.  T6 needs T5's payloads, so it brings T5.
 *
 * Payload layout, payload version 2 (mirrors qwen4_session_save_payload):
 *
 *   header   13 x u32  magic, version, ctx, prefill_cap, ctx_cap x2,
 *                      embd*hc, rows, n_layer, head_dim, idx_head_dim,
 *                      vocab, family tag 0x51573802
 *   tokens   rows x u32                                    ROW
 *   logits   vocab x f32                                   HEAD
 *   mtp_rows u32                                           MTP
 *   per layer, in order:
 *     linear     lin_state f32 [v_head][hd][hd],           HEAD
 *                lin_hist  f32 [conv-1][conv_dim]          HEAD
 *     attention  K, V f16 [rows][head_kv][head_dim],       ROW
 *                IK f32 [rows][idx_hd],                    ROW
 *                block_keys f16 [rows/4][idx_hd]           ROW
 *     nextn      the same four with mtp_rows rows          MTP
 *   ple_hist f32 [ple_conv-1][ple_ngram][embd][hc]         HEAD
 *   ple_prev 8 x u32 (n-gram context)                      HEAD
 *   mrope    i32 delta (0 for text)                        HEAD
 *   pos      rows x 4 x i32                                ROW
 *
 * The parser rebuilds this from the DS4_N_* shape macros of the loaded
 * model and fails hard unless the regions sum to the file length.  Row
 * indices assume token-major caches, as the save's size formula does.
 *
 * Facts about today's engine that shape the expected results:
 *  - Prefill never runs the predictor, so A has mtp_rows 0 and C has
 *    mtp_rows 0, while B has about N0+M (the predictor never wrote rows
 *    below N0).  B and C therefore differ in size: compare per region and
 *    never judge the MTP block.
 *  - ds4_session_sync splits a call into chunks of the session's prefill
 *    cap, counted from the start of that call (default 8192, see
 *    qwen4_prefill_chunk_tokens).  S1 itself has a boundary at 8192.  P1
 *    vs P3 then compares identical schedules; P1 vs P2 does not.
 *  - The public speculative call cannot tell "no draft" from "draft
 *    rejected"; the driver reads the session's qwen4_spec_cycles and
 *    qwen4_spec_accepted counters, which is why it includes ../ds4.c.
 *  - The prompt is the CLI's chat rendering of the story file, truncated
 *    to N tokens.  The cut lands inside the user message, so decode
 *    continues the story rather than writing an assistant reply.
 *
 * The driver never prints prompt or generated text: counts and results
 * only.  It writes every payload to --out (which must be new or empty),
 * never overwrites (O_EXCL) and deletes nothing.  One session exists at a
 * time.  Exit 0 when nothing failed, 1 on a hard failure (layout mismatch,
 * API error, T5 row difference, an RT check), 2 on usage errors.
 * --self-check needs no GPU and no model: it tests the parser and
 * comparator on synthetic payloads, the size formulas against literal
 * constants, the split's blob sizes and block ranges against the parser,
 * its blob headers on synthetic files, and SHA-256 against FIPS 180-4.
 */
#include "../ds4.c"

#include <dirent.h>

#define QS_PAYLOAD_TAG 0x51573802u  /* a literal copy of DS4_QWEN4_PAYLOAD_TAG; the self-check compares them */
#define QS_BLOCK_ROWS 4u            /* the indexer pools 4 rows into one block key */
#define QS_HEADER_BYTES (DS4_SESSION_PAYLOAD_U32_FIELDS * 4u)
#define QS_MAX_REGIONS (4 * DS4_MAX_LAYER + 8)  /* 4 per attention layer + 8 whole-model */
#define QS_IO_CHUNK (1u << 20)      /* 1 MiB reads keep the two compare buffers small */
#define QS_ACCEPT_CAP 17            /* the server's accepted-token buffer (toks[17]) */
#define QS_MAX_CONT 1024            /* continuation buffer bound; the default is 64 */
#define QS_MAX_PROMPT_REPEAT 64     /* story copies tried before giving up on a short file */
#define QS_RT_SMALL_ROWS 5          /* RT's small blobs: rows [0,5) and [4,9), each 5 rows and 1 block */
#define QS_RT_SMALL_FROM 4
#define QS_RT_SMALL_END (QS_RT_SMALL_FROM + QS_RT_SMALL_ROWS)
#define QS_MIB (1024.0 * 1024.0)

/* ---------------------------------------------------------------- layout */

typedef enum {
    QS_HEADER, QS_TOKENS, QS_LOGITS, QS_MTP_ROWS, QS_LIN_STATE, QS_LIN_HIST,
    QS_K, QS_V, QS_IK, QS_BLOCK_KEYS, QS_PLE_HIST, QS_PLE_PREV, QS_MROPE, QS_POS,
    QS_KIND_COUNT
} qs_kind;

static const char *const qs_kind_names[QS_KIND_COUNT] = {
    "header", "tokens", "logits", "mtp_rows", "lin_state", "lin_hist",
    "K", "V", "IK", "block_keys", "ple_hist", "ple_prev", "mrope", "pos",
};

typedef enum { QS_U32, QS_I32, QS_F16, QS_F32 } qs_elem;
static const uint32_t qs_elem_bytes[] = {4, 4, 2, 4};

typedef enum {
    QS_META,  /* payload header: sizes and the row count */
    QS_ROW,   /* one record per token (or per 4-token block): append-only */
    QS_HEAD,  /* fixed size, rewritten as tokens arrive */
    QS_MTP,   /* predictor block and its row count: reported, never judged */
} qs_class;

typedef struct {
    qs_kind kind;
    int layer;           /* model layer, or -1 for whole-model regions */
    qs_class cls;
    qs_elem elem;
    uint64_t rows;       /* tokens; blocks for block keys; 1 for HEAD and META */
    uint64_t row_bytes;
    uint64_t offset;     /* from the start of the file */
    uint64_t bytes;      /* rows * row_bytes */
} qs_region;

typedef struct {
    uint32_t rows;
    uint32_t mtp_rows;
    int n;
    qs_region r[QS_MAX_REGIONS];
    uint64_t total;      /* sum of region bytes: the expected file length */
} qs_layout;

static void qs_layout_add(qs_layout *l, qs_kind kind, int layer, qs_class cls,
                          qs_elem elem, uint64_t rows, uint64_t row_bytes) {
    if (l->n >= QS_MAX_REGIONS) {
        fprintf(stderr, "test_qwen_state_split: more than %d regions\n", QS_MAX_REGIONS);
        abort();
    }
    qs_region *r = &l->r[l->n++];
    *r = (qs_region){kind, layer, cls, elem, rows, row_bytes, l->total, rows * row_bytes};
    l->total += r->bytes;
}

/* Region by region, the order of qwen4_session_save_payload for g_ds4_shape. */
static void qs_layout_build(uint32_t rows, uint32_t mtp_rows, qs_layout *l) {
    memset(l, 0, sizeof(*l));
    l->rows = rows;
    l->mtp_rows = mtp_rows;
    const uint64_t kv_row = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM * 2u;
    const uint64_t ik_row = (uint64_t)DS4_N_INDEXER_HEAD_DIM * 4u;
    const uint64_t key_row = (uint64_t)DS4_N_INDEXER_HEAD_DIM * 2u;
    qs_layout_add(l, QS_HEADER, -1, QS_META, QS_U32, 1, QS_HEADER_BYTES);
    qs_layout_add(l, QS_TOKENS, -1, QS_ROW, QS_U32, rows, 4);
    qs_layout_add(l, QS_LOGITS, -1, QS_HEAD, QS_F32, 1, (uint64_t)DS4_N_VOCAB * 4u);
    qs_layout_add(l, QS_MTP_ROWS, -1, QS_MTP, QS_U32, 1, 4);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const int layer = (int)il;
        if (ds4_qwen4_layer_is_linear(il)) {
            qs_layout_add(l, QS_LIN_STATE, layer, QS_HEAD, QS_F32, 1,
                          (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM * DS4_N_LIN_HEAD_DIM * 4u);
            qs_layout_add(l, QS_LIN_HIST, layer, QS_HEAD, QS_F32, 1,
                          (uint64_t)(DS4_N_LIN_CONV - 1u) * DS4_N_LIN_CONV_DIM * 4u);
        } else {
            const bool mtp = ds4_qwen4_layer_is_nextn(il);
            const uint32_t n = mtp ? mtp_rows : rows;
            const qs_class cls = mtp ? QS_MTP : QS_ROW;
            qs_layout_add(l, QS_K, layer, cls, QS_F16, n, kv_row);
            qs_layout_add(l, QS_V, layer, cls, QS_F16, n, kv_row);
            qs_layout_add(l, QS_IK, layer, cls, QS_F32, n, ik_row);
            qs_layout_add(l, QS_BLOCK_KEYS, layer, cls, QS_F16, n / QS_BLOCK_ROWS, key_row);
        }
    }
    qs_layout_add(l, QS_PLE_HIST, -1, QS_HEAD, QS_F32, 1,
                  (uint64_t)(DS4_N_PLE_CONV - 1u) * DS4_N_PLE_NGRAM * DS4_N_EMBD * DS4_N_HC * 4u);
    qs_layout_add(l, QS_PLE_PREV, -1, QS_HEAD, QS_U32, 1, (uint64_t)DS4_MAX_PLE_NGRAM * 4u);
    qs_layout_add(l, QS_MROPE, -1, QS_HEAD, QS_I32, 1, 4);
    qs_layout_add(l, QS_POS, -1, QS_ROW, QS_I32, rows, 16);
}

static const char *qs_region_label(const qs_region *r, char *buf, size_t len) {
    if (r->layer < 0) snprintf(buf, len, "%s", qs_kind_names[r->kind]);
    else snprintf(buf, len, "%s%s L%d", r->cls == QS_MTP ? "mtp_" : "",
                  qs_kind_names[r->kind], r->layer);
    return buf;
}

static int qs_read_at(FILE *fp, uint64_t off, void *buf, size_t n, char *err, size_t errlen) {
    if (fseeko(fp, (off_t)off, SEEK_SET) != 0 || fread(buf, 1, n, fp) != n) {
        snprintf(err, errlen, "read of %zu bytes at offset %" PRIu64 " failed", n, off);
        return 1;
    }
    return 0;
}

static int qs_file_bytes(FILE *fp, uint64_t *out, char *err, size_t errlen) {
    struct stat st;
    if (fflush(fp) != 0 || fstat(fileno(fp), &st) != 0) {
        snprintf(err, errlen, "fstat failed: %s", strerror(errno));
        return 1;
    }
    *out = (uint64_t)st.st_size;
    return 0;
}

/* Parses a payload and proves that its regions cover the file exactly. */
static int qs_layout_read(FILE *fp, qs_layout *l, char *err, size_t errlen) {
    uint64_t file_bytes = 0;
    if (qs_file_bytes(fp, &file_bytes, err, errlen)) return 1;
    uint8_t raw[QS_HEADER_BYTES];
    if (file_bytes < sizeof(raw)) {
        snprintf(err, errlen, "file has %" PRIu64 " bytes, less than the %zu-byte header",
                 file_bytes, sizeof(raw));
        return 1;
    }
    if (qs_read_at(fp, 0, raw, sizeof(raw), err, errlen)) return 1;
    uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS];
    for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++) h[i] = payload_get_u32(raw + 4u * i);
    if (h[0] != DS4_SESSION_PAYLOAD_MAGIC) {
        snprintf(err, errlen, "bad magic 0x%08x", h[0]);
        return 1;
    }
    if (h[1] != DS4_SESSION_PAYLOAD_VERSION) {
        snprintf(err, errlen, "payload version %u, this driver parses version %u",
                 h[1], DS4_SESSION_PAYLOAD_VERSION);
        return 1;
    }
    if (h[12] != QS_PAYLOAD_TAG) {
        snprintf(err, errlen, "family tag 0x%08x is not Qwen3.8 (0x%08x)", h[12], QS_PAYLOAD_TAG);
        return 1;
    }
    if (h[6] != DS4_N_EMBD * DS4_N_HC || h[8] != DS4_N_LAYER || h[9] != DS4_N_HEAD_DIM ||
        h[10] != DS4_N_INDEXER_HEAD_DIM || h[11] != DS4_N_VOCAB) {
        snprintf(err, errlen,
                 "header shape (embd*hc %u, layers %u, head_dim %u, idx_hd %u, vocab %u) "
                 "differs from the model (%u, %u, %u, %u, %u)",
                 h[6], h[8], h[9], h[10], h[11], DS4_N_EMBD * DS4_N_HC, DS4_N_LAYER,
                 DS4_N_HEAD_DIM, DS4_N_INDEXER_HEAD_DIM, DS4_N_VOCAB);
        return 1;
    }
    const uint32_t rows = h[7];
    const uint64_t mtp_off = QS_HEADER_BYTES + (uint64_t)rows * 4u + (uint64_t)DS4_N_VOCAB * 4u;
    if (mtp_off + 4u > file_bytes) {
        snprintf(err, errlen, "file ends at %" PRIu64 " bytes, before mtp_rows at %" PRIu64
                 " (rows %u)", file_bytes, mtp_off, rows);
        return 1;
    }
    uint8_t mtp_raw[4];
    if (qs_read_at(fp, mtp_off, mtp_raw, sizeof(mtp_raw), err, errlen)) return 1;
    const uint32_t mtp_rows = payload_get_u32(mtp_raw);
    if (mtp_rows > rows) {
        snprintf(err, errlen, "mtp_rows %u exceeds rows %u", mtp_rows, rows);
        return 1;
    }
    qs_layout_build(rows, mtp_rows, l);
    if (l->total != file_bytes) {
        snprintf(err, errlen, "layout mismatch: regions sum to %" PRIu64 " bytes, file has %" PRIu64
                 " bytes (rows %u, mtp_rows %u)", l->total, file_bytes, rows, mtp_rows);
        return 1;
    }
    return 0;
}

typedef struct {
    FILE *fp;
    qs_layout l;
} qs_payload;

static int qs_payload_open(const char *path, qs_payload *p, char *err, size_t errlen) {
    char inner[384] = {0};
    p->fp = fopen(path, "rb");
    if (!p->fp) {
        snprintf(err, errlen, "open %s: %s", path, strerror(errno));
        return 1;
    }
    if (qs_layout_read(p->fp, &p->l, inner, sizeof(inner))) {
        snprintf(err, errlen, "%s: %s", path, inner);
        fclose(p->fp);
        p->fp = NULL;
        return 1;
    }
    return 0;
}

static void qs_payload_close(qs_payload *p) {
    if (p->fp) fclose(p->fp);
    p->fp = NULL;
}

/* ------------------------------------------------------------- comparing */

typedef struct {
    uint64_t elems, diff_elems, diff_rows, nonfinite;
    int64_t first_diff_row;   /* -1 when the spans are byte-equal */
    double max_abs, sum_abs, sum_sq_ref;
    uint64_t argmax_a, argmax_b;   /* F32 spans only */
    double best_a, best_b;
} qs_diff;

static double qs_elem_value(const uint8_t *p, qs_elem e) {
    switch (e) {
    case QS_U32: return (double)payload_get_u32(p);
    case QS_I32: return (double)(int32_t)payload_get_u32(p);
    case QS_F16: {
        uint16_t h;
        memcpy(&h, p, sizeof(h));
        return (double)f16_to_f32(h);
    }
    case QS_F32: {
        float f;
        memcpy(&f, p, sizeof(f));
        return (double)f;
    }
    }
    return 0.0;
}

static double qs_rms(const qs_diff *d) {
    const uint64_t finite = d->elems - d->nonfinite;
    return finite ? sqrt(d->sum_sq_ref / (double)finite) : 0.0;
}

/* max |a-b| over the RMS of the reference side (a). */
static double qs_rel(const qs_diff *d) {
    const double rms = qs_rms(d);
    if (rms > 0.0) return d->max_abs / rms;
    return d->max_abs > 0.0 ? INFINITY : 0.0;
}

/* Compares BYTES at off_a in fa with BYTES at off_b in fb, element-wise. */
static int qs_compare_span(FILE *fa, uint64_t off_a, FILE *fb, uint64_t off_b, uint64_t bytes,
                           uint64_t row_bytes, qs_elem elem, qs_diff *d, char *err, size_t errlen) {
    memset(d, 0, sizeof(*d));
    d->first_diff_row = -1;
    d->best_a = d->best_b = -INFINITY;
    const uint32_t esz = qs_elem_bytes[elem];
    uint8_t *ba = xmalloc(QS_IO_CHUNK), *bb = xmalloc(QS_IO_CHUNK);
    int64_t last_row = -1;
    int rc = 0;
    for (uint64_t done = 0; done < bytes && rc == 0;) {
        const size_t n = (size_t)(bytes - done < QS_IO_CHUNK ? bytes - done : QS_IO_CHUNK);
        rc = qs_read_at(fa, off_a + done, ba, n, err, errlen);
        if (rc == 0) rc = qs_read_at(fb, off_b + done, bb, n, err, errlen);
        if (rc != 0) break;
        const bool same = memcmp(ba, bb, n) == 0;
        for (size_t i = 0; i + esz <= n; i += esz) {
            const double va = qs_elem_value(ba + i, elem), vb = qs_elem_value(bb + i, elem);
            const uint64_t index = d->elems++;
            const bool finite = isfinite(va) && isfinite(vb);
            if (!finite) d->nonfinite++;
            else d->sum_sq_ref += va * va;
            if (elem == QS_F32) {
                if (isfinite(va) && va > d->best_a) { d->best_a = va; d->argmax_a = index; }
                if (isfinite(vb) && vb > d->best_b) { d->best_b = vb; d->argmax_b = index; }
            }
            if (same || memcmp(ba + i, bb + i, esz) == 0) continue;
            d->diff_elems++;
            const int64_t row = (int64_t)((done + i) / row_bytes);
            if (row != last_row) {
                d->diff_rows++;
                last_row = row;
                if (d->first_diff_row < 0) d->first_diff_row = row;
            }
            if (finite) {
                const double a = fabs(va - vb);
                if (a > d->max_abs) d->max_abs = a;
                d->sum_abs += a;
            }
        }
        done += n;
    }
    free(ba);
    free(bb);
    return rc;
}

static void qs_log(FILE *out, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void qs_log(FILE *out, const char *fmt, ...) {
    if (!out) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(out, fmt, ap);
    va_end(ap);
}

static int qs_check_aligned(const qs_layout *la, const qs_layout *lb, char *err, size_t errlen) {
    if (la->n != lb->n) {
        snprintf(err, errlen, "region counts differ: %d vs %d", la->n, lb->n);
        return 1;
    }
    for (int i = 0; i < la->n; i++) {
        if (la->r[i].kind != lb->r[i].kind || la->r[i].layer != lb->r[i].layer) {
            snprintf(err, errlen, "region %d differs in kind or layer", i);
            return 1;
        }
    }
    return 0;
}

typedef struct {
    int row_regions, row_equal;
    int head_regions, head_differ;
    bool mrope_equal;
    int first_bad;            /* index of the first differing ROW region, -1 if none */
    qs_diff first_bad_diff;
} qs_prefix_result;

/* T5: every ROW region of A against the first rows of B; HEAD regions whole. */
static int qs_compare_prefix(const qs_payload *a, const qs_payload *b, FILE *out,
                             qs_prefix_result *res, char *err, size_t errlen) {
    memset(res, 0, sizeof(*res));
    res->first_bad = -1;
    if (qs_check_aligned(&a->l, &b->l, err, errlen)) return 1;
    if (a->l.rows > b->l.rows) {
        snprintf(err, errlen, "A has %u rows, more than B's %u", a->l.rows, b->l.rows);
        return 1;
    }
    int head_n[QS_KIND_COUNT] = {0}, head_d[QS_KIND_COUNT] = {0};
    char label[64];
    for (int i = 0; i < a->l.n; i++) {
        const qs_region *ra = &a->l.r[i], *rb = &b->l.r[i];
        if (ra->cls == QS_META || ra->cls == QS_MTP) continue;
        if (ra->cls == QS_HEAD && ra->bytes != rb->bytes) {
            snprintf(err, errlen, "HEAD region %s sizes differ", qs_region_label(ra, label, sizeof(label)));
            return 1;
        }
        qs_diff d;
        if (qs_compare_span(a->fp, ra->offset, b->fp, rb->offset, ra->bytes, ra->row_bytes,
                            ra->elem, &d, err, errlen)) return 1;
        if (ra->cls == QS_HEAD) {
            res->head_regions++;
            head_n[ra->kind]++;
            if (d.diff_elems) {
                res->head_differ++;
                head_d[ra->kind]++;
            } else if (ra->kind == QS_MROPE) {
                res->mrope_equal = true;
            }
            continue;
        }
        res->row_regions++;
        if (d.diff_elems == 0) {
            res->row_equal++;
            continue;
        }
        qs_log(out, "    ROW DIFFERS: %s, first row %" PRId64 ", %" PRIu64 " of %" PRIu64
               " rows differ, max_abs %.6g\n", qs_region_label(ra, label, sizeof(label)),
               d.first_diff_row, d.diff_rows, ra->rows, d.max_abs);
        if (res->first_bad < 0) {
            res->first_bad = i;
            res->first_bad_diff = d;
        }
    }
    qs_log(out, "  row regions: %d compared against B's first rows, %d byte-equal\n",
           res->row_regions, res->row_equal);
    qs_log(out, "  head regions (expected to differ):");
    for (int k = 0; k < QS_KIND_COUNT; k++) {
        if (!head_n[k]) continue;
        qs_log(out, " %s %d/%d differ%s", qs_kind_names[k], head_d[k], head_n[k],
               k == QS_MROPE && !head_d[k] ? " (0 for text)" : "");
    }
    qs_log(out, "\n  mtp rows: A %u, B %u (not judged)\n", a->l.mtp_rows, b->l.mtp_rows);
    return 0;
}

typedef struct {
    bool all_equal;           /* every judged (non-MTP) region byte-equal */
    double max_rel;           /* over judged regions */
    double logits_max_abs;
    bool argmax_match;
    bool mtp_sizes_differ;
} qs_state_diff;

typedef struct {
    int regions, equal, worst_layer;
    uint64_t finite;
    double max_abs, sum_abs, max_rel;
} qs_agg;

static void qs_agg_add(qs_agg *g, const qs_region *r, const qs_diff *d) {
    const double rel = qs_rel(d);
    g->regions++;
    if (d->diff_elems == 0) g->equal++;
    g->finite += d->elems - d->nonfinite;
    g->sum_abs += d->sum_abs;
    if (d->max_abs > g->max_abs) g->max_abs = d->max_abs;
    if (g->regions == 1 || rel > g->max_rel) {
        g->max_rel = rel;
        g->worst_layer = r->layer;
    }
}

static void qs_agg_print(FILE *out, const char *name, const qs_agg *g) {
    char worst[16] = "-";
    if (g->equal < g->regions && g->worst_layer >= 0) snprintf(worst, sizeof(worst), "L%d", g->worst_layer);
    qs_log(out, "    %-11s %7d %5d %11.4g %11.4g %11.4g  %s\n", name, g->regions, g->equal,
           g->max_abs, g->finite ? g->sum_abs / (double)g->finite : 0.0, g->max_rel, worst);
}

/* T6/T7: two payloads with the same row count, region by region. */
static int qs_compare_states(const qs_payload *a, const qs_payload *b, bool verbose, FILE *out,
                             qs_state_diff *res, char *err, size_t errlen) {
    memset(res, 0, sizeof(*res));
    if (a->l.rows != b->l.rows) {
        snprintf(err, errlen, "row counts differ: %u vs %u", a->l.rows, b->l.rows);
        return 1;
    }
    if (qs_check_aligned(&a->l, &b->l, err, errlen)) return 1;
    qs_agg agg[QS_KIND_COUNT], mtp;
    memset(agg, 0, sizeof(agg));
    memset(&mtp, 0, sizeof(mtp));
    res->all_equal = true;
    res->argmax_match = true;
    char label[64];
    for (int i = 0; i < a->l.n; i++) {
        const qs_region *ra = &a->l.r[i], *rb = &b->l.r[i];
        if (ra->bytes != rb->bytes) {
            if (ra->cls == QS_MTP) {
                res->mtp_sizes_differ = true;
                continue;
            }
            snprintf(err, errlen, "region %s sizes differ", qs_region_label(ra, label, sizeof(label)));
            return 1;
        }
        qs_diff d;
        if (qs_compare_span(a->fp, ra->offset, b->fp, rb->offset, ra->bytes, ra->row_bytes,
                            ra->elem, &d, err, errlen)) return 1;
        if (ra->cls == QS_MTP) {
            qs_agg_add(&mtp, ra, &d);
            continue;
        }
        qs_agg_add(&agg[ra->kind], ra, &d);
        if (d.diff_elems) {
            res->all_equal = false;
            if (verbose) {
                qs_log(out, "    differs: %s, %" PRIu64 " of %" PRIu64 " rows, first row %" PRId64
                       ", max_abs %.4g, rel %.4g\n", qs_region_label(ra, label, sizeof(label)),
                       d.diff_rows, ra->rows, d.first_diff_row, d.max_abs, qs_rel(&d));
            }
        }
        const double rel = qs_rel(&d);
        if (rel > res->max_rel) res->max_rel = rel;
        if (ra->kind == QS_LOGITS) {
            res->logits_max_abs = d.max_abs;
            res->argmax_match = d.argmax_a == d.argmax_b;
        }
    }
    qs_log(out, "    %-11s %7s %5s %11s %11s %11s  %s\n", "region", "count", "equal",
           "max_abs", "mean_abs", "max_rel", "worst");
    for (int k = 0; k < QS_KIND_COUNT; k++) {
        if (agg[k].regions) qs_agg_print(out, qs_kind_names[k], &agg[k]);
    }
    if (res->mtp_sizes_differ) {
        qs_log(out, "    MTP block: not judged (mtp_rows %u vs %u)\n", a->l.mtp_rows, b->l.mtp_rows);
    } else if (mtp.regions) {
        qs_agg_print(out, "MTP (info)", &mtp);
    }
    qs_log(out, "    logits: max_abs %.4g, argmax match %s\n", res->logits_max_abs,
           res->argmax_match ? "yes" : "no");
    return 0;
}

static int qs_compare_paths(const char *pa, const char *pb, bool verbose, FILE *out,
                            qs_state_diff *res, char *err, size_t errlen) {
    qs_payload *a = xcalloc(1, sizeof(*a)), *b = xcalloc(1, sizeof(*b));
    int rc = qs_payload_open(pa, a, err, errlen);
    if (rc == 0) rc = qs_payload_open(pb, b, err, errlen);
    if (rc == 0) rc = qs_compare_states(a, b, verbose, out, res, err, errlen);
    qs_payload_close(a);
    qs_payload_close(b);
    free(a);
    free(b);
    return rc;
}

static void qs_verdict_text(const qs_state_diff *d, int match, int n, char *buf, size_t len) {
    if (d->all_equal) {
        snprintf(buf, len, "byte-equal, greedy continuation identical for %d/%d", match, n);
    } else {
        snprintf(buf, len, "close: max rel diff %.3g, greedy continuation identical for %d/%d",
                 d->max_rel, match, n);
    }
}

/* ---------------------------------------------------------------- config */

enum { QS_ONLY_T5 = 1u, QS_ONLY_T6 = 2u, QS_ONLY_T7 = 4u, QS_ONLY_RT = 8u, QS_ONLY_ALL = 15u };

typedef struct {
    const char *model;
    const char *prompt_path;
    const char *out_dir;
    unsigned only;   /* QS_ONLY_* bits of the tests to run */
    int ctx;
    int n0;          /* T5 and RT prefill */
    int m;           /* T5 and RT decode */
    int n1;          /* T7 prefill */
    int cut1, cut2;  /* T7 S2 cuts */
    int cont;        /* greedy continuation length */
    uint32_t prefill_chunk;   /* 0: engine default, as the server without --prefill-chunk */
    bool verbose;
    bool self_check;
} qs_config;

static const qs_config qs_defaults = {
    .prompt_path = "tests/long_context_story_prompt.txt",
    .only = QS_ONLY_ALL,
    .ctx = 32768,
    .n0 = 6002,      /* about 6000; 6002 mod 4 = 2 leaves a partial block key */
    .m = 600,
    .n1 = 12003,     /* about 12000; mod 4 = 3 */
    .cut1 = 4001,    /* odd, not a multiple of 4 or of the 8192 default chunk */
    .cut2 = 9002,    /* mod 4 = 2, past the 8192 chunk boundary */
    .cont = 64,
};

/* B must end inside a block key: one more token moves off a multiple of 4. */
static int qs_decode_target(int n0, int m) {
    const int target = n0 + m;
    return target % 4 == 0 ? target + 1 : target;
}

/* RT's cuts: a inside the prefill and b inside the decode, both odd, so
 * neither is a multiple of 4.  n is T5's decode target. */
typedef struct {
    int a, b, n;
} qs_rt_cuts;

static qs_rt_cuts qs_rt_cuts_for(const qs_config *c) {
    const int n = qs_decode_target(c->n0, c->m);
    return (qs_rt_cuts){(int)((int64_t)c->n0 * 2 / 3) | 1, (c->n0 + (n - c->n0) / 2) | 1, n};
}

static int qs_validate(const qs_config *c, uint32_t chunk, char *err, size_t errlen) {
    const int target = qs_decode_target(c->n0, c->m);
    const qs_rt_cuts rt = qs_rt_cuts_for(c);
    const int ch = (int)chunk;
    if (c->ctx <= 0) snprintf(err, errlen, "--ctx must be positive");
    else if (c->n0 <= 0 || c->n0 % 4 == 0) snprintf(err, errlen, "--n0 %d must be positive and not a multiple of 4", c->n0);
    else if (c->m <= 0) snprintf(err, errlen, "--decode must be positive");
    else if (c->cont <= 0 || c->cont > QS_MAX_CONT) snprintf(err, errlen, "--continue must be in 1..%d", QS_MAX_CONT);
    else if (target + c->cont >= c->ctx) snprintf(err, errlen, "N0+M+continuation %d does not fit --ctx %d", target + c->cont, c->ctx);
    else if (c->n1 <= 0 || c->n1 % 4 == 0) snprintf(err, errlen, "--n1 %d must be positive and not a multiple of 4", c->n1);
    else if (c->n1 + c->cont >= c->ctx) snprintf(err, errlen, "N1+continuation %d does not fit --ctx %d", c->n1 + c->cont, c->ctx);
    else if (!(0 < c->cut1 && c->cut1 < c->cut2 && c->cut2 < c->n1)) snprintf(err, errlen, "cuts must satisfy 0 < cut1 < cut2 < n1");
    else if (c->cut1 % 4 == 0 || c->cut2 % 4 == 0) snprintf(err, errlen, "cuts %d and %d must not be multiples of 4", c->cut1, c->cut2);
    else if (ch <= 0) snprintf(err, errlen, "prefill chunk is 0");
    else if (c->cut1 % ch == 0 || c->cut2 % ch == 0) snprintf(err, errlen, "cuts %d and %d must not be multiples of the prefill chunk %d", c->cut1, c->cut2, ch);
    else if ((c->only & QS_ONLY_RT) &&
             !(QS_RT_SMALL_END <= rt.a && rt.a < c->n0 && c->n0 < rt.b && rt.b < rt.n)) {
        snprintf(err, errlen, "RT cuts a %d, b %d need %d <= a < N0 %d < b < N %d: raise --n0 or --decode",
                 rt.a, rt.b, QS_RT_SMALL_END, c->n0, rt.n);
    } else return 0;
    return 1;
}

static void qs_usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s -m QWEN_GGUF --out DIR [options]\n"
            "       %s --self-check\n"
            "  --only LIST        tests to run, of T5,T6,T7,RT (default all; T6 brings T5)\n"
            "  --ctx N            session context (default %d)\n"
            "  --n0 N             T5 and RT prefill tokens, not a multiple of 4 (default %d)\n"
            "  --decode N         T5 and RT MTP decode tokens (default %d)\n"
            "  --n1 N             T7 prefill tokens, not a multiple of 4 (default %d)\n"
            "  --cut1 N --cut2 N  T7 S2 cuts (default %d, %d)\n"
            "  --continue N       greedy continuation tokens (default %d)\n"
            "  --prompt FILE      story text (default %s)\n"
            "  --prefill-chunk N  as the server's --prefill-chunk (default: engine default)\n"
            "  -v                 print every differing region\n"
            "--out must be a new or empty directory; payloads stay there.\n",
            argv0, argv0, qs_defaults.ctx, qs_defaults.n0, qs_defaults.m, qs_defaults.n1,
            qs_defaults.cut1, qs_defaults.cut2, qs_defaults.cont, qs_defaults.prompt_path);
}

static bool qs_parse_int(const char *s, int *out) {
    char *end = NULL;
    errno = 0;
    const long v = strtol(s, &end, 10);
    if (errno || end == s || *end || v < 0 || v > INT_MAX) return false;
    *out = (int)v;
    return true;
}

/* A comma list of test names into QS_ONLY_* bits; an empty or unknown name
 * is an error. */
static int qs_parse_only(const char *list, unsigned *out) {
    static const struct { const char *name; unsigned bit; } tests[] = {
        {"T5", QS_ONLY_T5}, {"T6", QS_ONLY_T6}, {"T7", QS_ONLY_T7}, {"RT", QS_ONLY_RT},
    };
    unsigned mask = 0;
    for (const char *p = list;;) {
        const size_t len = strcspn(p, ",");
        bool known = false;
        for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
            if (strlen(tests[i].name) == len && !strncmp(p, tests[i].name, len)) {
                mask |= tests[i].bit;
                known = true;
            }
        }
        if (!known) return 1;
        p += len;
        if (!*p) break;
        p++;
    }
    if (mask & QS_ONLY_T6) mask |= QS_ONLY_T5;   /* T6 replays from T5's payloads */
    *out = mask;
    return 0;
}

static int qs_parse_args(int argc, char **argv, qs_config *c) {
    *c = qs_defaults;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const bool has_value = i + 1 < argc;
        int *int_dst = NULL;
        if (!strcmp(a, "--self-check")) { c->self_check = true; continue; }
        if (!strcmp(a, "-v")) { c->verbose = true; continue; }
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) { qs_usage(argv[0]); return 2; }
        if (!has_value) {
            fprintf(stderr, "%s: unknown option or missing value\n", a);
            return 2;
        }
        if (!strcmp(a, "-m") || !strcmp(a, "--model")) { c->model = argv[++i]; continue; }
        if (!strcmp(a, "--out")) { c->out_dir = argv[++i]; continue; }
        if (!strcmp(a, "--prompt")) { c->prompt_path = argv[++i]; continue; }
        if (!strcmp(a, "--only")) {
            if (qs_parse_only(argv[++i], &c->only)) {
                fprintf(stderr, "--only %s: expected a comma list of T5, T6, T7, RT\n", argv[i]);
                return 2;
            }
            continue;
        }
        if (!strcmp(a, "--ctx")) int_dst = &c->ctx;
        else if (!strcmp(a, "--n0")) int_dst = &c->n0;
        else if (!strcmp(a, "--decode")) int_dst = &c->m;
        else if (!strcmp(a, "--n1")) int_dst = &c->n1;
        else if (!strcmp(a, "--cut1")) int_dst = &c->cut1;
        else if (!strcmp(a, "--cut2")) int_dst = &c->cut2;
        else if (!strcmp(a, "--continue")) int_dst = &c->cont;
        else if (!strcmp(a, "--prefill-chunk")) {
            int v = 0;
            if (!qs_parse_int(argv[++i], &v)) {
                fprintf(stderr, "%s: expected a non-negative integer\n", a);
                return 2;
            }
            c->prefill_chunk = (uint32_t)v;
            continue;
        } else {
            fprintf(stderr, "unknown option %s\n", a);
            return 2;
        }
        if (!qs_parse_int(argv[++i], int_dst)) {
            fprintf(stderr, "%s: expected a non-negative integer\n", a);
            return 2;
        }
    }
    if (!c->self_check && (!c->model || !c->out_dir)) {
        qs_usage(argv[0]);
        return 2;
    }
    return 0;
}

/* --------------------------------------------------------------- session */

#ifdef DS4_HAS_QWEN4_GPU
#define QS_GPU_BUILD 1
static uint32_t qs_session_chunk(ds4_session *s) { return s->qwen4_graph.cap_tokens; }
static void qs_spec_counts(ds4_session *s, uint64_t *cycles, uint64_t *accepted) {
    *cycles = s->qwen4_spec_cycles;
    *accepted = s->qwen4_spec_accepted;
}
#else
#define QS_GPU_BUILD 0
/* CPU builds have no Qwen3.8 sessions; main() stops before any run calls these. */
static uint32_t qs_session_chunk(ds4_session *s) { (void)s; abort(); }
static void qs_spec_counts(ds4_session *s, uint64_t *cycles, uint64_t *accepted) {
    (void)s; (void)cycles; (void)accepted;
    abort();
}
#endif

typedef struct {
    const qs_config *cfg;
    ds4_engine *e;
    const ds4_tokens *prompt;   /* max(N0, N1) rendered tokens */
    uint32_t chunk;             /* the session's prefill chunk */
    int files;                  /* payloads and blobs saved so far */
    uint64_t bytes;
} qs_run;

static int qs_sync_prefix(ds4_session *s, const ds4_tokens *all, int n, char *err, size_t errlen) {
    if (n > all->len) {
        snprintf(err, errlen, "sync to %d tokens, only %d available", n, all->len);
        return 1;
    }
    ds4_tokens prefix = *all;
    prefix.len = n;
    if (ds4_session_sync(s, &prefix, err, errlen) != 0) return 1;
    if (ds4_session_pos(s) != n) {
        snprintf(err, errlen, "sync to %d tokens left the session at %d", n, ds4_session_pos(s));
        return 1;
    }
    return 0;
}

typedef enum { QS_SAVE_FULL, QS_SAVE_ROWS, QS_SAVE_HEAD } qs_save_kind;

static const char *const qs_save_size_fn[] = {
    "ds4_session_payload_bytes", "ds4_session_rows_bytes", "ds4_session_head_bytes",
};

static ds4_row_cursor qs_cursor(int pos) { return (ds4_row_cursor){(uint32_t)pos}; }

/* What the engine promises a save of KIND will write. */
static uint64_t qs_save_expect(ds4_session *s, qs_save_kind kind, int from, int to) {
    switch (kind) {
    case QS_SAVE_FULL: return ds4_session_payload_bytes(s);
    case QS_SAVE_ROWS: return ds4_session_rows_bytes(s, qs_cursor(from), qs_cursor(to));
    case QS_SAVE_HEAD: return ds4_session_head_bytes(s);
    }
    return 0;
}

static int qs_save_write(ds4_session *s, FILE *fp, qs_save_kind kind, int from, int to,
                         char *err, size_t errlen) {
    switch (kind) {
    case QS_SAVE_FULL: return ds4_session_save_payload(s, fp, err, errlen);
    case QS_SAVE_ROWS: return ds4_session_save_rows(s, fp, qs_cursor(from), qs_cursor(to), err, errlen);
    case QS_SAVE_HEAD: return ds4_session_save_head(s, fp, err, errlen);
    }
    return 1;
}

/* A new file for writing.  O_EXCL: a result is never overwritten. */
static FILE *qs_create(const char *path, char *err, size_t errlen) {
    const int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) {
        snprintf(err, errlen, "create %s: %s", path, strerror(errno));
        return NULL;
    }
    FILE *fp = fdopen(fd, "wb");
    if (!fp) {
        snprintf(err, errlen, "fdopen %s: %s", path, strerror(errno));
        close(fd);
    }
    return fp;
}

/* Saves a full payload, rows [from, to) or the head to OUT/NAME, and fails
 * unless the file is as long as the engine said.  On failure a partial file
 * may remain; the driver deletes nothing. */
static int qs_save_as(qs_run *x, ds4_session *s, qs_save_kind kind, int from, int to, const char *name,
                      char *path, size_t path_len, char *err, size_t errlen) {
    char inner[384] = {0};
    const uint64_t expect = qs_save_expect(s, kind, from, to);
    snprintf(path, path_len, "%s/%s", x->cfg->out_dir, name);
    if (expect == 0) {
        snprintf(err, errlen, "%s is 0 before %s (rewound, position != tokens, or no split)",
                 qs_save_size_fn[kind], name);
        return 1;
    }
    FILE *fp = qs_create(path, err, errlen);
    if (!fp) return 1;
    int rc = qs_save_write(s, fp, kind, from, to, inner, sizeof(inner));
    if (fclose(fp) != 0 && rc == 0) {
        snprintf(inner, sizeof(inner), "close: %s", strerror(errno));
        rc = 1;
    }
    if (rc != 0) {
        snprintf(err, errlen, "save %s: %s", path, inner);
        return 1;
    }
    struct stat st;
    memset(&st, 0, sizeof(st));
    if (stat(path, &st) != 0 || (uint64_t)st.st_size != expect) {
        snprintf(err, errlen, "%s has %lld bytes, %s promised %" PRIu64,
                 path, (long long)st.st_size, qs_save_size_fn[kind], expect);
        return 1;
    }
    x->files++;
    x->bytes += expect;
    if (kind == QS_SAVE_ROWS) {
        printf("  saved %s: %.1f MiB, rows %d..%d\n", path, (double)expect / QS_MIB, from, to);
    } else {
        printf("  saved %s: %.1f MiB, %s at %d\n", path, (double)expect / QS_MIB,
               kind == QS_SAVE_HEAD ? "head" : "rows", ds4_session_pos(s));
    }
    return 0;
}

static int qs_save(qs_run *x, ds4_session *s, const char *name, char *path, size_t path_len,
                   char *err, size_t errlen) {
    return qs_save_as(x, s, QS_SAVE_FULL, 0, 0, name, path, path_len, err, errlen);
}

/* Opens a blob for a load and gives its file size as the blob length, as a
 * store would. */
static FILE *qs_open_blob(const char *path, uint64_t *bytes, char *err, size_t errlen) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        snprintf(err, errlen, "open %s: %s", path, strerror(errno));
        return NULL;
    }
    if (qs_file_bytes(fp, bytes, err, errlen)) {
        fclose(fp);
        return NULL;
    }
    return fp;
}

/* ds4_session_load_rows of PATH as rows [from, to), with the file size plus
 * EXTRA as the blob length. */
static int qs_try_rows(ds4_session *s, const char *path, int from, int to, int extra,
                       char *err, size_t errlen) {
    char inner[384] = {0};
    uint64_t bytes = 0;
    FILE *fp = qs_open_blob(path, &bytes, inner, sizeof(inner));
    int rc = 1;
    if (fp) {
        rc = ds4_session_load_rows(s, fp, qs_cursor(from), qs_cursor(to), (uint64_t)((int64_t)bytes + extra),
                                   inner, sizeof(inner));
        fclose(fp);
    }
    if (rc != 0) snprintf(err, errlen, "rows %s: %s", path, inner);
    return rc;
}

/* ds4_session_load_head of PATH with the first N of TOKENS. */
static int qs_try_head(ds4_session *s, const char *path, const ds4_tokens *tokens, int n,
                       char *err, size_t errlen) {
    char inner[384] = {0};
    uint64_t bytes = 0;
    FILE *fp = NULL;
    int rc = 1;
    if (n < 0 || n > tokens->len) snprintf(inner, sizeof(inner), "%d tokens asked, %d held", n, tokens->len);
    else fp = qs_open_blob(path, &bytes, inner, sizeof(inner));
    if (fp) {
        rc = ds4_session_load_head(s, fp, bytes, tokens->v, (uint32_t)n, inner, sizeof(inner));
        fclose(fp);
    }
    if (rc != 0) snprintf(err, errlen, "head %s: %s", path, inner);
    return rc;
}

static int qs_load(ds4_session *s, const char *path, int expect_rows, char *err, size_t errlen) {
    char inner[384] = {0};
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        snprintf(err, errlen, "open %s: %s", path, strerror(errno));
        return 1;
    }
    uint64_t bytes = 0;
    int rc = qs_file_bytes(fp, &bytes, inner, sizeof(inner));
    if (rc == 0) rc = ds4_session_load_payload(s, fp, bytes, inner, sizeof(inner)) != 0;
    fclose(fp);
    if (rc != 0) {
        snprintf(err, errlen, "load %s: %s", path, inner);
        return 1;
    }
    if (ds4_session_pos(s) != expect_rows) {
        snprintf(err, errlen, "load %s left the session at %d, expected %d", path,
                 ds4_session_pos(s), expect_rows);
        return 1;
    }
    return 0;
}

static int qs_session_open(qs_run *x, ds4_session **s, char *err, size_t errlen) {
    *s = NULL;
    if (ds4_session_create(s, x->e, x->cfg->ctx) != 0) {
        snprintf(err, errlen, "ds4_session_create(ctx %d) failed (see the engine log)", x->cfg->ctx);
        return 1;
    }
    return 0;
}

static void qs_session_close(ds4_session **s) {
    if (*s) ds4_session_free(*s);
    *s = NULL;
}

/* N greedy tokens by plain eval (no MTP). */
static int qs_greedy(ds4_session *s, int n, int *out, char *err, size_t errlen) {
    for (int i = 0; i < n; i++) {
        out[i] = ds4_session_argmax(s);
        if (out[i] < 0) {
            snprintf(err, errlen, "argmax failed at continuation token %d", i);
            return 1;
        }
        if (ds4_session_eval(s, out[i], err, errlen) != 0) return 1;
    }
    return 0;
}

/* Fresh session: load PATH, then N greedy tokens by plain eval (no MTP). */
static int qs_continue(qs_run *x, const char *path, int rows, int n, int *out, char *err, size_t errlen) {
    ds4_session *s = NULL;
    const double t0 = now_sec();
    int rc = qs_session_open(x, &s, err, errlen);
    if (rc == 0) rc = qs_load(s, path, rows, err, errlen);
    if (rc == 0) rc = qs_greedy(s, n, out, err, errlen);
    qs_session_close(&s);
    if (rc == 0) printf("  continued %s by %d tokens: %.1f s\n", path, n, now_sec() - t0);
    return rc;
}

static int qs_leading_match(const int *a, const int *b, int n) {
    int i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}

typedef struct {
    int calls, tokens;
    int plain;        /* calls with no draft to verify */
    int verified;     /* verify cycles (qwen4_spec_cycles) */
    int accepted;     /* cycles whose first draft was accepted (qwen4_spec_accepted) */
    int commits[4];   /* calls that committed 1, 2 or 3 tokens */
} qs_decode_stats;

/* The server's greedy decode (ignore_eos, think HIGH) until pos == target. */
static int qs_decode(qs_run *x, ds4_session *s, int target, qs_decode_stats *st, char *err, size_t errlen) {
    const int eos = ds4_token_eos(x->e);
    const ds4_think_mode think = ds4_think_mode_for_context(DS4_THINK_HIGH, x->cfg->ctx);
    memset(st, 0, sizeof(*st));
    while (ds4_session_pos(s) < target) {
        const int pos = ds4_session_pos(s);
        const int tok = ds4_session_argmax_ignoring_eos(s, think);
        if (tok < 0) {
            snprintf(err, errlen, "no non-EOS token at position %d", pos);
            return 1;
        }
        uint64_t c0, a0, c1, a1;
        int toks[QS_ACCEPT_CAP];
        qs_spec_counts(s, &c0, &a0);
        const int n = ds4_session_eval_speculative_argmax_ignoring_eos(
            s, tok, target - pos, eos, think, toks, QS_ACCEPT_CAP, err, errlen);
        if (n < 1 || n > 3 || ds4_session_pos(s) != pos + n) {
            if (n >= 1) snprintf(err, errlen, "speculative eval returned %d at %d, session now at %d",
                                 n, pos, ds4_session_pos(s));
            return 1;
        }
        qs_spec_counts(s, &c1, &a1);
        st->calls++;
        st->tokens += n;
        st->commits[n]++;
        st->verified += (int)(c1 - c0);
        st->accepted += (int)(a1 - a0);
        if (c1 == c0) st->plain++;
    }
    if (ds4_session_pos(s) != target) {
        snprintf(err, errlen, "decode overshot to %d, target %d", ds4_session_pos(s), target);
        return 1;
    }
    return 0;
}

/* --------------------------------------------------------------- results */

typedef enum { QS_PASS, QS_FAIL, QS_INFO, QS_SKIP } qs_verdict;
static const char *const qs_verdict_names[] = {"PASS", "FAIL", "INFO", "SKIP"};

typedef struct {
    const char *name;
    qs_verdict verdict;
    double seconds;
    char note[384];
} qs_result;

static void qs_fail(qs_result *r, const char *err) {
    r->verdict = QS_FAIL;
    snprintf(r->note, sizeof(r->note), "%s", err);
    printf("  error: %s\n", err);
}

static void qs_finish(qs_result *r, double t0) {
    r->seconds = now_sec() - t0;
    printf("  %s %s (%.1f s)\n", r->name, qs_verdict_names[r->verdict], r->seconds);
}

typedef struct {
    char a_path[PATH_MAX], b_path[PATH_MAX];
    bool have_a, have_b;
    ds4_tokens b_tokens;
} qs_t5_out;

/* ------------------------------------------------------------------- T5 */

static void qs_test5(qs_run *x, qs_t5_out *o, qs_result *r) {
    const qs_config *c = x->cfg;
    const double t0 = now_sec();
    const int target = qs_decode_target(c->n0, c->m);
    char err[512] = {0}, name[64];
    ds4_session *s = NULL;
    qs_decode_stats st;
    *r = (qs_result){.name = "T5", .verdict = QS_FAIL};
    printf("\nT5 rows are append-only\n");
    printf("  N0 %d (mod 4 = %d), MTP decode to %d (mod 4 = %d)\n", c->n0, c->n0 % 4, target, target % 4);
    if (qs_session_open(x, &s, err, sizeof(err))) goto fail;
    double t = now_sec();
    if (qs_sync_prefix(s, x->prompt, c->n0, err, sizeof(err))) goto fail;
    printf("  prefill %d tokens: %.1f s\n", c->n0, now_sec() - t);
    snprintf(name, sizeof(name), "t5_A_n%d.bin", c->n0);
    if (qs_save(x, s, name, o->a_path, sizeof(o->a_path), err, sizeof(err))) goto fail;
    o->have_a = true;
    t = now_sec();
    if (qs_decode(x, s, target, &st, err, sizeof(err))) goto fail;
    const double dt = now_sec() - t;
    printf("  decode %d tokens: %.1f s (%.1f tok/s), %d calls: %d without a draft, %d verify cycles, "
           "first draft accepted %d, rejected %d; commits of 1/2/3 tokens: %d/%d/%d\n",
           st.tokens, dt, dt > 0 ? st.tokens / dt : 0.0, st.calls, st.plain, st.verified, st.accepted,
           st.verified - st.accepted, st.commits[1], st.commits[2], st.commits[3]);
    ds4_tokens_copy(&o->b_tokens, ds4_session_tokens(s));
    snprintf(name, sizeof(name), "t5_B_n%d.bin", target);
    if (qs_save(x, s, name, o->b_path, sizeof(o->b_path), err, sizeof(err))) goto fail;
    o->have_b = true;
    qs_session_close(&s);

    qs_payload *a = xcalloc(1, sizeof(*a)), *b = xcalloc(1, sizeof(*b));
    qs_prefix_result pr;
    int rc = qs_payload_open(o->a_path, a, err, sizeof(err));
    if (rc == 0) rc = qs_payload_open(o->b_path, b, err, sizeof(err));
    if (rc == 0) rc = qs_compare_prefix(a, b, stdout, &pr, err, sizeof(err));
    qs_payload_close(a);
    qs_payload_close(b);
    free(a);
    free(b);
    if (rc != 0) goto fail;
    if (pr.row_equal == pr.row_regions) {
        r->verdict = QS_PASS;
        snprintf(r->note, sizeof(r->note), "%d row regions byte-equal; first draft accepted in %d/%d cycles",
                 pr.row_regions, st.accepted, st.verified);
    } else {
        snprintf(r->note, sizeof(r->note), "%d of %d row regions differ",
                 pr.row_regions - pr.row_equal, pr.row_regions);
    }
    qs_finish(r, t0);
    return;
fail:
    qs_session_close(&s);
    qs_fail(r, err);
    qs_finish(r, t0);
}

/* ------------------------------------------------------------------- T6 */

static void qs_test6(qs_run *x, const qs_t5_out *t5, qs_result *r) {
    const qs_config *c = x->cfg;
    const double t0 = now_sec();
    char err[512] = {0}, name[64], c_path[PATH_MAX], verdict[256];
    ds4_session *s = NULL;
    *r = (qs_result){.name = "T6", .verdict = QS_FAIL};
    printf("\nT6 head + replay gives the same state\n");
    if (!t5->have_a || !t5->have_b) {
        r->verdict = QS_SKIP;
        snprintf(r->note, sizeof(r->note), "needs payloads A and B from T5");
        qs_finish(r, t0);
        return;
    }
    const int rows = t5->b_tokens.len;
    if (qs_session_open(x, &s, err, sizeof(err))) goto fail;
    if (qs_load(s, t5->a_path, x->cfg->n0, err, sizeof(err))) goto fail;
    double t = now_sec();
    if (qs_sync_prefix(s, &t5->b_tokens, rows, err, sizeof(err))) goto fail;
    printf("  load A, replay %d tokens: %.1f s\n", rows - c->n0, now_sec() - t);
    snprintf(name, sizeof(name), "t6_C_n%d.bin", rows);
    if (qs_save(x, s, name, c_path, sizeof(c_path), err, sizeof(err))) goto fail;
    qs_session_close(&s);

    qs_state_diff d;
    printf("  B vs C (rows %d)\n", rows);
    if (qs_compare_paths(t5->b_path, c_path, c->verbose, stdout, &d, err, sizeof(err))) goto fail;
    int *from_b = xcalloc((size_t)c->cont, sizeof(int)), *from_c = xcalloc((size_t)c->cont, sizeof(int));
    int rc = qs_continue(x, t5->b_path, rows, c->cont, from_b, err, sizeof(err));
    if (rc == 0) rc = qs_continue(x, c_path, rows, c->cont, from_c, err, sizeof(err));
    const int match = rc == 0 ? qs_leading_match(from_b, from_c, c->cont) : 0;
    free(from_b);
    free(from_c);
    if (rc != 0) goto fail;
    qs_verdict_text(&d, match, c->cont, verdict, sizeof(verdict));
    printf("  verdict: %s\n", verdict);
    if (d.all_equal && match < c->cont) {
        printf("  warning: byte-equal states continued differently: plain decode is not deterministic\n");
    }
    r->verdict = d.all_equal ? QS_PASS : QS_INFO;
    snprintf(r->note, sizeof(r->note), "%s", verdict);
    qs_finish(r, t0);
    return;
fail:
    qs_session_close(&s);
    qs_fail(r, err);
    qs_finish(r, t0);
}

/* ------------------------------------------------------------------- T7 */

/* The chunk boundaries ds4_session_sync makes for these cuts (counted from
 * the start of each sync call). */
static void qs_print_schedule(const char *label, const int *cuts, int n_cuts, int n1, uint32_t chunk) {
    printf("  %s chunks:", label);
    int start = 0;
    for (int i = 0; i <= n_cuts; i++) {
        const int end = i < n_cuts ? cuts[i] : n1;
        for (int p = start; p < end; p += (int)chunk) {
            printf(" [%d,%d)", p, p + (int)chunk < end ? p + (int)chunk : end);
        }
        start = end;
    }
    printf("\n");
}

/* Fresh session: sync each cut and save it, then sync N1 and save FINAL. */
static int qs_schedule(qs_run *x, const char *tag, const int *cuts, int n_cuts, char *final_path,
                       size_t final_len, char *err, size_t errlen) {
    const int n1 = x->cfg->n1;
    char name[64], path[PATH_MAX];
    ds4_session *s = NULL;
    const double t0 = now_sec();
    qs_print_schedule(tag, cuts, n_cuts, n1, x->chunk);
    int rc = qs_session_open(x, &s, err, errlen);
    if (rc == 0 && qs_session_chunk(s) != x->chunk) {
        snprintf(err, errlen, "session prefill chunk %u differs from the probe's %u",
                 qs_session_chunk(s), x->chunk);
        rc = 1;
    }
    for (int i = 0; rc == 0 && i < n_cuts; i++) {
        rc = qs_sync_prefix(s, x->prompt, cuts[i], err, errlen);
        snprintf(name, sizeof(name), "t7_%s_cut%d.bin", tag, cuts[i]);
        if (rc == 0) rc = qs_save(x, s, name, path, sizeof(path), err, errlen);
    }
    if (rc == 0) rc = qs_sync_prefix(s, x->prompt, n1, err, errlen);
    snprintf(name, sizeof(name), "t7_P%c_n%d.bin", tag[1], n1);
    if (rc == 0) rc = qs_save(x, s, name, final_path, final_len, err, errlen);
    qs_session_close(&s);
    if (rc == 0) printf("  %s: %.1f s\n", tag, now_sec() - t0);
    return rc;
}

static void qs_test7(qs_run *x, qs_result *r) {
    const qs_config *c = x->cfg;
    const double t0 = now_sec();
    char err[512] = {0}, p1[PATH_MAX], p2[PATH_MAX], p3[PATH_MAX], v2[256], v3[256] = "skipped";
    int s3_cuts[8], n_s3 = 0;
    int *cont1 = NULL, *cont2 = NULL, *cont3 = NULL;
    *r = (qs_result){.name = "T7", .verdict = QS_FAIL};
    printf("\nT7 a prefill boundary changes nothing\n");
    printf("  N1 %d (mod 4 = %d), prefill chunk %u\n", c->n1, c->n1 % 4, x->chunk);
    /* At most 8 cuts: the last call starts on a multiple, so sync's own
     * chunking keeps every later boundary on one too. */
    for (int p = (int)x->chunk; p < c->n1 && n_s3 < 8; p += (int)x->chunk) s3_cuts[n_s3++] = p;
    const int s2_cuts[2] = {c->cut1, c->cut2};
    if (qs_schedule(x, "S1", NULL, 0, p1, sizeof(p1), err, sizeof(err))) goto fail;
    if (qs_schedule(x, "S2", s2_cuts, 2, p2, sizeof(p2), err, sizeof(err))) goto fail;
    if (n_s3 && qs_schedule(x, "S3", s3_cuts, n_s3, p3, sizeof(p3), err, sizeof(err))) goto fail;
    if (!n_s3) printf("  S3: skipped, N1 %d is not past one prefill chunk %u\n", c->n1, x->chunk);

    qs_state_diff d2, d3 = {0};
    printf("  P1 vs P2\n");
    if (qs_compare_paths(p1, p2, c->verbose, stdout, &d2, err, sizeof(err))) goto fail;
    if (n_s3) {
        printf("  P1 vs P3\n");
        if (qs_compare_paths(p1, p3, c->verbose, stdout, &d3, err, sizeof(err))) goto fail;
    }
    cont1 = xcalloc((size_t)c->cont, sizeof(int));
    cont2 = xcalloc((size_t)c->cont, sizeof(int));
    cont3 = xcalloc((size_t)c->cont, sizeof(int));
    if (qs_continue(x, p1, c->n1, c->cont, cont1, err, sizeof(err))) goto fail;
    if (qs_continue(x, p2, c->n1, c->cont, cont2, err, sizeof(err))) goto fail;
    if (n_s3 && qs_continue(x, p3, c->n1, c->cont, cont3, err, sizeof(err))) goto fail;
    qs_verdict_text(&d2, qs_leading_match(cont1, cont2, c->cont), c->cont, v2, sizeof(v2));
    if (n_s3) qs_verdict_text(&d3, qs_leading_match(cont1, cont3, c->cont), c->cont, v3, sizeof(v3));
    printf("  verdict P2: %s\n  verdict P3: %s\n", v2, v3);
    r->verdict = d2.all_equal && (!n_s3 || d3.all_equal) ? QS_PASS : QS_INFO;
    snprintf(r->note, sizeof(r->note), "P2 %s; P3 %s", v2, v3);
    free(cont1);
    free(cont2);
    free(cont3);
    qs_finish(r, t0);
    return;
fail:
    free(cont1);
    free(cont2);
    free(cont3);
    qs_fail(r, err);
    qs_finish(r, t0);
}

/* ------------------------------------------------------------------- RT */

typedef struct {
    char rows_early[PATH_MAX];   /* rows [0,a) saved at a */
    char head_a[PATH_MAX];
    char small[2][PATH_MAX];     /* rows [0,5) and [4,9), saved at a */
    char small_cut[PATH_MAX];    /* the first half of small[0] */
    char f1[PATH_MAX];
    char rows[3][PATH_MAX];      /* rows [0,a) [a,b) [b,n), saved at n */
    char head_n[PATH_MAX];
    char f2[PATH_MAX], f3[PATH_MAX];
} qs_rt_files;

/* Saves to rt_rows_FROM_TO_atPOS.bin, rt_head_atPOS.bin or rt_TAG_nPOS.bin. */
static int qs_rt_save(qs_run *x, ds4_session *s, qs_save_kind kind, int from, int to, const char *tag,
                      char *path, char *err, size_t errlen) {
    char name[96];
    const int pos = ds4_session_pos(s);
    if (kind == QS_SAVE_ROWS) snprintf(name, sizeof(name), "rt_rows_%d_%d_at%d.bin", from, to, pos);
    else if (kind == QS_SAVE_HEAD) snprintf(name, sizeof(name), "rt_head_at%d.bin", pos);
    else snprintf(name, sizeof(name), "rt_%s_n%d.bin", tag, pos);
    return qs_save_as(x, s, kind, from, to, name, path, PATH_MAX, err, errlen);
}

/* The session is valid at POS and its row cursor says so. */
static int qs_expect_cursor(ds4_session *s, int pos, char *err, size_t errlen) {
    ds4_row_cursor c = {0};
    if (!ds4_session_checkpoint_valid(s) || ds4_session_pos(s) != pos ||
        ds4_session_row_cursor(s, &c) != 0 || c.pos != (uint32_t)pos) {
        snprintf(err, errlen, "expected a valid session with row cursor %d: valid %d, position %d, cursor %u",
                 pos, ds4_session_checkpoint_valid(s), ds4_session_pos(s), c.pos);
        return 1;
    }
    return 0;
}

/* A save of rows [from, to) outside the session is refused and changes
 * nothing. */
static int qs_expect_save_refused(ds4_session *s, int from, int to, char *err, size_t errlen) {
    char inner[384] = {0};
    const int pos = ds4_session_pos(s);
    FILE *fp = tmpfile();
    if (!fp) {
        snprintf(err, errlen, "tmpfile: %s", strerror(errno));
        return 1;
    }
    const int rc = ds4_session_save_rows(s, fp, qs_cursor(from), qs_cursor(to), inner, sizeof(inner));
    fclose(fp);
    if (rc == 0 || !strstr(inner, "outside the session")) {
        snprintf(err, errlen, "save of rows %d..%d at position %d: %s", from, to, pos,
                 rc == 0 ? "accepted" : inner);
        return 1;
    }
    if (from > to && ds4_session_rows_bytes(s, qs_cursor(from), qs_cursor(to)) != 0) {
        snprintf(err, errlen, "ds4_session_rows_bytes(%d, %d) is not 0", from, to);
        return 1;
    }
    printf("  refused save of rows %d..%d at %d: %s\n", from, to, pos, inner);
    return qs_expect_cursor(s, pos, err, errlen);
}

/* Begins a row load and loads rows [bounds[i], bounds[i+1]) from PATHS[i]
 * for i < N; every step must succeed. */
static int qs_begin_rows(ds4_session *s, const char *const *paths, const int *bounds, int n,
                         char *err, size_t errlen) {
    char inner[384] = {0};
    if (ds4_session_load_rows_begin(s, inner, sizeof(inner)) != 0) {
        snprintf(err, errlen, "load_rows_begin: %s", inner);
        return 1;
    }
    for (int i = 0; i < n; i++) {
        if (qs_try_rows(s, paths[i], bounds[i], bounds[i + 1], 0, err, errlen)) return 1;
    }
    return 0;
}

/* A refused load: RC is nonzero, GOT names WANT, and the session is left
 * invalid at position 0 with no row load open. */
static int qs_expect_refused(ds4_session *s, const char *what, int rc, const char *got, const char *want,
                             const char *small, char *err, size_t errlen) {
    char again[512] = {0};
    ds4_row_cursor c = {0};
    if (rc == 0) {
        snprintf(err, errlen, "%s was accepted", what);
        return 1;
    }
    if (!strstr(got, want)) {
        snprintf(err, errlen, "%s failed with \"%s\", expected \"%s\"", what, got, want);
        return 1;
    }
    if (ds4_session_checkpoint_valid(s) || ds4_session_pos(s) != 0 || ds4_session_row_cursor(s, &c) == 0) {
        snprintf(err, errlen, "%s left the session valid, or at position %d", what, ds4_session_pos(s));
        return 1;
    }
    if (qs_try_rows(s, small, 0, QS_RT_SMALL_ROWS, 0, again, sizeof(again)) == 0 ||
        !strstr(again, "not begun")) {
        snprintf(err, errlen, "%s left the row load open (%s)", what, again[0] ? again : "rows accepted");
        return 1;
    }
    printf("  refused %s: %s\n", what, got);
    return 0;
}

/* Whole-file byte compare.  *at is the first differing offset, or the
 * shorter length when only the sizes differ. */
static int qs_files_equal(const char *pa, const char *pb, bool *equal, uint64_t *at, char *err, size_t errlen) {
    FILE *fa = fopen(pa, "rb"), *fb = fopen(pb, "rb");
    uint8_t *ba = xmalloc(QS_IO_CHUNK), *bb = xmalloc(QS_IO_CHUNK);
    uint64_t na = 0, nb = 0, off = 0;
    int rc = 1;
    if (!fa || !fb) {
        snprintf(err, errlen, "open %s: %s", fa ? pb : pa, strerror(errno));
        goto done;
    }
    if (qs_file_bytes(fa, &na, err, errlen) || qs_file_bytes(fb, &nb, err, errlen)) goto done;
    *equal = na == nb;
    *at = na < nb ? na : nb;
    while (off < *at) {
        const size_t k = *at - off > QS_IO_CHUNK ? QS_IO_CHUNK : (size_t)(*at - off);
        if (fread(ba, 1, k, fa) != k || fread(bb, 1, k, fb) != k) {
            snprintf(err, errlen, "short read comparing %s and %s", pa, pb);
            goto done;
        }
        if (memcmp(ba, bb, k) != 0) {
            size_t i = 0;
            while (ba[i] == bb[i]) i++;
            *equal = false;
            *at = off + i;
            break;
        }
        off += k;
    }
    rc = 0;
done:
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    free(ba);
    free(bb);
    return rc;
}

/* The first BYTES of SRC as a new file DST. */
static int qs_copy_prefix(const char *src, const char *dst, uint64_t bytes, char *err, size_t errlen) {
    FILE *in = fopen(src, "rb");
    uint8_t *buf = xmalloc((size_t)bytes + 1u);
    int rc = 1;
    if (!in) snprintf(err, errlen, "open %s: %s", src, strerror(errno));
    else if (fread(buf, 1, (size_t)bytes, in) != (size_t)bytes) snprintf(err, errlen, "short read of %s", src);
    else {
        FILE *out = qs_create(dst, err, errlen);
        if (out) {
            rc = fwrite(buf, 1, (size_t)bytes, out) != (size_t)bytes;
            if (fclose(out) != 0) rc = 1;
            if (rc) snprintf(err, errlen, "write %s: %s", dst, strerror(errno));
        }
    }
    if (in) fclose(in);
    free(buf);
    return rc;
}

/* Two identity calls agree; prints its first bytes. */
static int qs_rt_identity(ds4_engine *e, char *err, size_t errlen) {
    uint8_t a[32], b[32];
    char inner[384] = {0};
    if (ds4_engine_state_identity(e, a, inner, sizeof(inner)) != 0 ||
        ds4_engine_state_identity(e, b, inner, sizeof(inner)) != 0) {
        snprintf(err, errlen, "ds4_engine_state_identity: %s", inner);
        return 1;
    }
    if (memcmp(a, b, sizeof(a)) != 0) {
        snprintf(err, errlen, "two ds4_engine_state_identity calls differ");
        return 1;
    }
    printf("  state identity ");
    for (int i = 0; i < 8; i++) printf("%02x", a[i]);
    printf("... (stable across calls)\n");
    return 0;
}

/* S1: rows [0,a), head(a) and the small blobs at a; the decode to n; then
 * F1, the three row blobs and head(n).  TOKENS gets S1's n tokens. */
static int qs_rt_source(qs_run *x, const qs_rt_cuts *cut, qs_rt_files *f, ds4_tokens *tokens,
                        char *err, size_t errlen) {
    ds4_session *s = NULL;
    qs_decode_stats st;
    const int bounds[4] = {0, cut->a, cut->b, cut->n};
    const double t = now_sec();
    int rc = 1;
    if (qs_session_open(x, &s, err, errlen)) return 1;
    if (!ds4_session_row_split_supported(s)) {
        snprintf(err, errlen, "ds4_session_row_split_supported is false for a Qwen3.8 GPU session");
        goto done;
    }
    if (qs_sync_prefix(s, x->prompt, cut->a, err, errlen) ||
        qs_expect_cursor(s, cut->a, err, errlen) ||
        qs_rt_save(x, s, QS_SAVE_ROWS, 0, cut->a, NULL, f->rows_early, err, errlen) ||
        qs_rt_save(x, s, QS_SAVE_HEAD, 0, 0, NULL, f->head_a, err, errlen) ||
        qs_rt_save(x, s, QS_SAVE_ROWS, 0, QS_RT_SMALL_ROWS, NULL, f->small[0], err, errlen) ||
        qs_rt_save(x, s, QS_SAVE_ROWS, QS_RT_SMALL_FROM, QS_RT_SMALL_END, NULL, f->small[1], err, errlen) ||
        qs_expect_save_refused(s, cut->a, cut->a + 1, err, errlen) ||
        qs_expect_save_refused(s, QS_RT_SMALL_ROWS, QS_RT_SMALL_FROM, err, errlen) ||
        qs_sync_prefix(s, x->prompt, x->cfg->n0, err, errlen) ||
        qs_decode(x, s, cut->n, &st, err, errlen)) {
        goto done;
    }
    printf("  S1: sync %d, sync %d, MTP decode to %d (%d verify cycles): %.1f s\n",
           cut->a, x->cfg->n0, cut->n, st.verified, now_sec() - t);
    ds4_tokens_copy(tokens, ds4_session_tokens(s));
    if (qs_rt_save(x, s, QS_SAVE_FULL, 0, 0, "F1", f->f1, err, errlen)) goto done;
    for (int i = 0; i < 3; i++) {
        if (qs_rt_save(x, s, QS_SAVE_ROWS, bounds[i], bounds[i + 1], NULL, f->rows[i], err, errlen)) goto done;
    }
    rc = qs_rt_save(x, s, QS_SAVE_HEAD, 0, 0, NULL, f->head_n, err, errlen);
done:
    qs_session_close(&s);
    return rc;
}

/* S2: the three row blobs and head(n) into S, F2, then CONT greedy tokens. */
static int qs_rt_split_load(qs_run *x, const qs_rt_cuts *cut, qs_rt_files *f, const ds4_tokens *tokens,
                            ds4_session *s, int *cont, char *err, size_t errlen) {
    const char *const rows[3] = {f->rows[0], f->rows[1], f->rows[2]};
    const int bounds[4] = {0, cut->a, cut->b, cut->n};
    const double t = now_sec();
    if (qs_begin_rows(s, rows, bounds, 3, err, errlen) ||
        qs_try_head(s, f->head_n, tokens, cut->n, err, errlen) ||
        qs_expect_cursor(s, cut->n, err, errlen)) {
        return 1;
    }
    printf("  S2: split load of %d rows: %.1f s\n", cut->n, now_sec() - t);
    if (qs_rt_save(x, s, QS_SAVE_FULL, 0, 0, "F2", f->f2, err, errlen) ||
        qs_greedy(s, x->cfg->cont, cont, err, errlen)) {
        return 1;
    }
    return 0;
}

/* Bad loads into S: each is refused and leaves S invalid with no load open. */
static int qs_rt_negatives(qs_run *x, const qs_rt_cuts *cut, qs_rt_files *f, const ds4_tokens *tokens,
                           ds4_session *s, char *err, size_t errlen) {
    const char *const rows[3] = {f->rows[0], f->rows[1], f->rows[2]};
    const int bounds[4] = {0, cut->a, cut->b, cut->n};
    const char *small = f->small[0];
    char got[512] = {0};
    uint64_t small_bytes = 0;
    FILE *fp = qs_open_blob(small, &small_bytes, err, errlen);
    if (!fp) return 1;
    fclose(fp);
    const int cut_bytes = (int)(small_bytes / 2u);
    snprintf(f->small_cut, sizeof(f->small_cut), "%s/rt_rows_0_%d_cut.bin", x->cfg->out_dir, QS_RT_SMALL_ROWS);
    if (qs_copy_prefix(small, f->small_cut, (uint64_t)cut_bytes, err, errlen)) return 1;
    int rc;

    rc = qs_try_rows(s, small, 0, QS_RT_SMALL_ROWS, 0, got, sizeof(got));
    if (qs_expect_refused(s, "rows without a begin", rc, got, "not begun", small, err, errlen)) return 1;

    if (qs_begin_rows(s, rows, bounds, 0, err, errlen)) return 1;
    rc = qs_try_rows(s, small, 0, QS_RT_SMALL_ROWS, -1, got, sizeof(got));
    if (qs_expect_refused(s, "a row blob length one byte short", rc, got, "does not match rows", small, err, errlen)) {
        return 1;
    }
    if (qs_begin_rows(s, rows, bounds, 0, err, errlen)) return 1;
    rc = qs_try_rows(s, f->small_cut, 0, QS_RT_SMALL_ROWS, (int)small_bytes - cut_bytes, got, sizeof(got));
    if (qs_expect_refused(s, "a truncated row blob", rc, got, "failed to read", small, err, errlen)) return 1;

    if (qs_begin_rows(s, rows, bounds, 0, err, errlen)) return 1;
    rc = qs_try_rows(s, f->small[1], 0, QS_RT_SMALL_ROWS, 0, got, sizeof(got));
    if (qs_expect_refused(s, "a blob of other rows", rc, got, "holds rows", small, err, errlen)) return 1;

    if (qs_begin_rows(s, rows, bounds, 1, err, errlen)) return 1;
    rc = qs_try_rows(s, rows[2], cut->b, cut->n, 0, got, sizeof(got));
    if (qs_expect_refused(s, "rows out of order", rc, got, "expects rows from", small, err, errlen)) return 1;

    if (qs_begin_rows(s, rows, bounds, 3, err, errlen)) return 1;
    rc = qs_try_head(s, f->head_n, tokens, cut->n - 1, got, sizeof(got));
    if (qs_expect_refused(s, "a head with one token too few", rc, got, "head load has", small, err, errlen)) {
        return 1;
    }
    if (qs_begin_rows(s, rows, bounds, 1, err, errlen)) return 1;
    rc = qs_try_head(s, f->head_n, tokens, cut->a, got, sizeof(got));
    return qs_expect_refused(s, "a head of another position", rc, got, "head blob is for position", small,
                             err, errlen);
}

/* S3: rows [0,a) saved at n, head(a), then a sync to n: F3. */
static int qs_rt_replay(qs_run *x, const qs_rt_cuts *cut, qs_rt_files *f, const ds4_tokens *tokens,
                        char *err, size_t errlen) {
    ds4_session *s = NULL;
    const char *const rows[1] = {f->rows[0]};
    const int bounds[2] = {0, cut->a};
    const double t = now_sec();
    int rc = qs_session_open(x, &s, err, errlen);
    if (rc == 0) rc = qs_begin_rows(s, rows, bounds, 1, err, errlen);
    if (rc == 0) rc = qs_try_head(s, f->head_a, tokens, cut->a, err, errlen);
    if (rc == 0) rc = qs_expect_cursor(s, cut->a, err, errlen);
    if (rc == 0) rc = qs_sync_prefix(s, tokens, cut->n, err, errlen);
    if (rc == 0) rc = qs_rt_save(x, s, QS_SAVE_FULL, 0, 0, "F3", f->f3, err, errlen);
    qs_session_close(&s);
    if (rc == 0) printf("  S3: split load of %d rows, replay %d: %.1f s\n", cut->a, cut->n - cut->a, now_sec() - t);
    return rc;
}

/* The hard checks on the saved files: rows [0,a) are the same bytes at a
 * and at n, F2 equals F1 outside the MTP block, and F2 has no MTP rows. */
static int qs_rt_judge(const qs_rt_files *f, char *err, size_t errlen) {
    bool same = false;
    uint64_t at = 0;
    qs_state_diff d;
    qs_payload p = {0};
    if (qs_files_equal(f->rows_early, f->rows[0], &same, &at, err, errlen)) return 1;
    if (!same) {
        snprintf(err, errlen, "%s and %s differ at byte %" PRIu64, f->rows_early, f->rows[0], at);
        return 1;
    }
    printf("  rows [0,a) at a and at n: byte-equal\n  F1 vs F2\n");
    if (qs_compare_paths(f->f1, f->f2, true, stdout, &d, err, errlen)) return 1;
    if (!d.all_equal) {
        snprintf(err, errlen, "F2 differs from F1 outside the MTP block (max rel %.3g)", d.max_rel);
        return 1;
    }
    if (qs_payload_open(f->f2, &p, err, errlen)) return 1;
    const uint32_t mtp_rows = p.l.mtp_rows;
    qs_payload_close(&p);
    if (mtp_rows != 0) {
        snprintf(err, errlen, "F2 has %u MTP rows after a split load, expected 0", mtp_rows);
        return 1;
    }
    return 0;
}

static void qs_test_rt(qs_run *x, qs_result *r) {
    const qs_config *c = x->cfg;
    const double t0 = now_sec();
    const qs_rt_cuts cut = qs_rt_cuts_for(c);
    char err[512] = {0};
    qs_rt_files *f = xcalloc(1, sizeof(*f));
    int *from_f1 = xcalloc((size_t)c->cont, sizeof(int)), *from_s2 = xcalloc((size_t)c->cont, sizeof(int));
    ds4_tokens tokens = {0};
    ds4_session *s = NULL;
    qs_state_diff d3 = {0};
    *r = (qs_result){.name = "RT", .verdict = QS_FAIL};
    printf("\nRT row and head blobs round-trip a session\n");
    printf("  a %d, N0 %d, b %d, n %d\n", cut.a, c->n0, cut.b, cut.n);
    if (qs_rt_identity(x->e, err, sizeof(err)) ||
        qs_rt_source(x, &cut, f, &tokens, err, sizeof(err)) ||
        qs_session_open(x, &s, err, sizeof(err)) ||
        qs_rt_split_load(x, &cut, f, &tokens, s, from_s2, err, sizeof(err)) ||
        qs_rt_negatives(x, &cut, f, &tokens, s, err, sizeof(err))) {
        goto fail;
    }
    qs_session_close(&s);
    if (qs_rt_replay(x, &cut, f, &tokens, err, sizeof(err)) ||
        qs_rt_judge(f, err, sizeof(err))) {
        goto fail;
    }
    printf("  F1 vs F3\n");
    if (qs_compare_paths(f->f1, f->f3, c->verbose, stdout, &d3, err, sizeof(err)) ||
        qs_continue(x, f->f1, cut.n, c->cont, from_f1, err, sizeof(err))) {
        goto fail;
    }
    const int match = qs_leading_match(from_f1, from_s2, c->cont);
    r->verdict = QS_PASS;
    snprintf(r->note, sizeof(r->note),
             "F2 = F1 outside MTP; greedy from F1 and S2 identical for %d/%d; F3 %s (max rel %.3g, argmax %s)",
             match, c->cont, d3.all_equal ? "byte-equal" : "close", d3.max_rel, d3.argmax_match ? "same" : "differs");
    printf("  verdict: %s\n", r->note);
    goto done;
fail:
    qs_session_close(&s);
    qs_fail(r, err);
done:
    ds4_tokens_free(&tokens);
    free(from_f1);
    free(from_s2);
    free(f);
    qs_finish(r, t0);
}

/* ------------------------------------------------------------------ run */

static int qs_prepare_out_dir(const char *dir, char *err, size_t errlen) {
    if (mkdir(dir, 0755) != 0 && errno != EEXIST) {
        snprintf(err, errlen, "mkdir %s: %s", dir, strerror(errno));
        return 1;
    }
    DIR *d = opendir(dir);
    if (!d) {
        snprintf(err, errlen, "open %s: %s", dir, strerror(errno));
        return 1;
    }
    const struct dirent *ent;
    int entries = 0;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") && strcmp(ent->d_name, "..")) entries++;
    }
    closedir(d);
    if (entries) {
        snprintf(err, errlen, "--out %s is not empty: results are never overwritten, choose a new directory", dir);
        return 1;
    }
    return 0;
}

static int qs_read_text(const char *path, char **out, char *err, size_t errlen) {
    FILE *fp = fopen(path, "rb");
    struct stat st;
    if (!fp || fstat(fileno(fp), &st) != 0) {
        snprintf(err, errlen, "open %s: %s", path, strerror(errno));
        if (fp) fclose(fp);
        return 1;
    }
    char *buf = xmalloc((size_t)st.st_size + 1u);
    const size_t n = fread(buf, 1, (size_t)st.st_size, fp);
    fclose(fp);
    if (n != (size_t)st.st_size) {
        free(buf);
        snprintf(err, errlen, "read %s: short read", path);
        return 1;
    }
    buf[n] = '\0';
    *out = buf;
    return 0;
}

/* The CLI's chat rendering of the story, repeated until it reaches NEED
 * tokens, then truncated to exactly NEED. */
static int qs_build_prompt(ds4_engine *e, const qs_config *c, int need, ds4_tokens *out,
                           char *err, size_t errlen) {
    char *story = NULL;
    if (qs_read_text(c->prompt_path, &story, err, errlen)) return 1;
    const size_t story_len = strlen(story);
    const ds4_think_mode think = ds4_think_mode_for_context(DS4_THINK_HIGH, c->ctx);
    for (int reps = 1; reps <= QS_MAX_PROMPT_REPEAT; reps *= 2) {
        char *text = xmalloc((story_len + 2u) * (size_t)reps + 1u);
        size_t at = 0;
        for (int i = 0; i < reps; i++) {
            if (i) { text[at++] = '\n'; text[at++] = '\n'; }
            memcpy(text + at, story, story_len);
            at += story_len;
        }
        text[at] = '\0';
        ds4_tokens t = {0};
        ds4_chat_begin(e, &t);
        ds4_chat_append_think_prefix(e, &t, think);
        ds4_chat_append_message(e, &t, "user", text);
        ds4_chat_append_assistant_prefix(e, &t, think);
        free(text);
        if (t.len >= need) {
            printf("prompt: %s x%d rendered to %d tokens, using the first %d\n",
                   c->prompt_path, reps, t.len, need);
            t.len = need;
            *out = t;
            free(story);
            return 0;
        }
        ds4_tokens_free(&t);
    }
    free(story);
    snprintf(err, errlen, "%s repeated %d times renders fewer than %d tokens",
             c->prompt_path, QS_MAX_PROMPT_REPEAT, need);
    return 1;
}

static int qs_probe_chunk(qs_run *x, char *err, size_t errlen) {
    ds4_session *s = NULL;
    if (qs_session_open(x, &s, err, errlen)) return 1;
    x->chunk = qs_session_chunk(s);
    qs_session_close(&s);
    return 0;
}

static int qs_run_all(const qs_config *c) {
    char err[512] = {0};
    /* Everything but the chunk rule before the slow model load; a chunk
     * past the context makes no cut a multiple of it. */
    if (qs_validate(c, (uint32_t)c->ctx + 1u, err, sizeof(err)) ||
        qs_prepare_out_dir(c->out_dir, err, sizeof(err))) {
        fprintf(stderr, "%s\n", err);
        return 2;
    }
    const double t_load = now_sec();
    ds4_engine *e = NULL;
    ds4_engine_options opt = {
        .model_path = c->model,
#ifdef __APPLE__
        .backend = DS4_BACKEND_METAL,
#else
        .backend = DS4_BACKEND_CUDA,   /* the ROCm build runs behind the CUDA backend id */
#endif
        .context_size = c->ctx,
        .prefill_chunk = c->prefill_chunk,
        .mtp_draft_tokens = 1,         /* server default */
        .mtp_margin = 3.0f,            /* server default */
        .glm_mtp = true,               /* the server's --mtp */
        .placement_ctx_hint = c->ctx,
        .placement_session_count_hint = 1,   /* one session at a time, as an unbatched server */
    };
    if (ds4_engine_open(&e, &opt) != 0) {
        fprintf(stderr, "ds4_engine_open %s failed\n", c->model);
        return 1;
    }
    printf("model loaded: %.1f s\n", now_sec() - t_load);
    int exit_code = 1;
    ds4_tokens prompt = {0};
    qs_t5_out t5 = {0};
    qs_result res[4] = {{0}};
    qs_run x = {.cfg = c, .e = e, .prompt = &prompt};
    if (!ds4_engine_is_qwen4(e) || ds4_engine_mtp_draft_tokens(e) < 2) {
        fprintf(stderr, "needs a Qwen3.8 model with its MTP block on a GPU backend\n");
        goto done;
    }
    if (qs_probe_chunk(&x, err, sizeof(err))) {
        fprintf(stderr, "%s\n", err);
        goto done;
    }
    if (qs_validate(c, x.chunk, err, sizeof(err))) {
        fprintf(stderr, "%s\n", err);
        exit_code = 2;   /* the sizes do not fit this model's prefill chunk: a usage error */
        goto done;
    }
    if (qs_build_prompt(e, c, c->n0 > c->n1 ? c->n0 : c->n1, &prompt, err, sizeof(err))) {
        fprintf(stderr, "%s\n", err);
        goto done;
    }
    const double t_tests = now_sec();
    int n_res = 0;
    if (c->only & QS_ONLY_T5) qs_test5(&x, &t5, &res[n_res++]);
    if (c->only & QS_ONLY_T6) qs_test6(&x, &t5, &res[n_res++]);
    if (c->only & QS_ONLY_T7) qs_test7(&x, &res[n_res++]);
    if (c->only & QS_ONLY_RT) qs_test_rt(&x, &res[n_res++]);
    printf("\nsummary (tests %.1f s after model load)\n", now_sec() - t_tests);
    printf("  %-4s %-7s %8s  %s\n", "test", "verdict", "seconds", "note");
    exit_code = 0;
    for (int i = 0; i < n_res; i++) {
        printf("  %-4s %-7s %8.1f  %s\n", res[i].name, qs_verdict_names[res[i].verdict],
               res[i].seconds, res[i].note);
        if (res[i].verdict == QS_FAIL) exit_code = 1;
    }
    printf("  files: %d saved, %.2f GiB in %s (kept)\n", x.files,
           (double)x.bytes / (QS_MIB * 1024.0), c->out_dir);
done:
    ds4_tokens_free(&t5.b_tokens);
    ds4_tokens_free(&prompt);
    ds4_engine_close(e);
    return exit_code;
}

/* ------------------------------------------------------------ self-check */

static void qs_expect(int *failures, bool ok, const char *what) {
    if (ok) return;
    (*failures)++;
    printf("self-check FAIL: %s\n", what);
}

/* Independent of qs_layout_build: literal sizes of the Qwen3.8 Flash shape. */
static uint64_t qs_exp_total(uint64_t rows, uint64_t mtp) {
    return 52 + rows * 4 + 993280 + 4 + 36 * (3145728 + 122880) +
           12 * (rows * 2560 + rows / 4 * 256) + mtp * 2560 + mtp / 4 * 256 +
           368640 + 32 + 4 + rows * 16;
}

/* The same for the 9-layer test shape. */
static uint64_t qs_mini_total(uint64_t rows, uint64_t mtp) {
    return 52 + rows * 4 + 993280 + 4 + 6 * (24576 + 3840) +
           2 * (rows * 384 + rows / 4 * 64) + mtp * 384 + mtp / 4 * 64 +
           9216 + 32 + 4 + rows * 16;
}

static void qs_check_layout_shape(int *f, uint64_t (*total)(uint64_t, uint64_t),
                                  int linear, int attention, const char *shape) {
    static const uint32_t cases[][2] = {{6002, 0}, {6603, 6602}, {1, 0}, {4, 4}, {0, 0}, {23, 22}};
    char what[160];
    int n_linear = 0, n_attention = 0, n_nextn = 0;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (ds4_qwen4_layer_is_linear(il)) n_linear++;
        else if (ds4_qwen4_layer_is_nextn(il)) n_nextn++;
        else {
            n_attention++;
            snprintf(what, sizeof(what), "%s: attention layer %u is every 4th", shape, il);
            qs_expect(f, (il + 1) % 4 == 0, what);
        }
    }
    snprintf(what, sizeof(what), "%s: %d linear, %d attention, 1 nextn layers (got %d, %d, %d)",
             shape, linear, attention, n_linear, n_attention, n_nextn);
    qs_expect(f, n_linear == linear && n_attention == attention && n_nextn == 1, what);
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        qs_layout l;
        qs_layout_build(cases[i][0], cases[i][1], &l);
        snprintf(what, sizeof(what), "%s: total for rows %u, mtp %u is %" PRIu64 ", literal %" PRIu64,
                 shape, cases[i][0], cases[i][1], l.total, total(cases[i][0], cases[i][1]));
        qs_expect(f, l.total == total(cases[i][0], cases[i][1]), what);
        snprintf(what, sizeof(what), "%s: %d regions", shape, 8 + 2 * linear + 4 * (attention + 1));
        qs_expect(f, l.n == 8 + 2 * linear + 4 * (attention + 1), what);
        uint64_t at = 0;
        bool contiguous = true;
        for (int k = 0; k < l.n; k++) {
            contiguous = contiguous && l.r[k].offset == at && l.r[k].bytes == l.r[k].rows * l.r[k].row_bytes;
            at += l.r[k].bytes;
        }
        snprintf(what, sizeof(what), "%s: regions are contiguous and sum to the total", shape);
        qs_expect(f, contiguous && at == l.total, what);
#ifdef DS4_HAS_QWEN4_GPU
        const uint64_t save = (uint64_t)QS_HEADER_BYTES + (uint64_t)cases[i][0] * 4u +
                              (uint64_t)DS4_N_VOCAB * 4u + qwen4_payload_tensor_bytes(cases[i][0], cases[i][1]);
        snprintf(what, sizeof(what), "%s: total matches qwen4_payload_tensor_bytes for rows %u", shape, cases[i][0]);
        qs_expect(f, save == l.total, what);
#endif
    }
}

typedef struct {
    qs_kind kind;
    int layer;
    uint64_t row;
    uint64_t elem;
    double delta;
} qs_poke;

static uint32_t qs_hash(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint32_t x = a * 0x9e3779b9u ^ b * 0x85ebca6bu ^ c * 0xc2b2ae35u ^ d * 0x27d4eb2fu;
    x ^= x >> 15;
    x *= 0x2c1b3c6du;
    x ^= x >> 12;
    x *= 0x297a2d39u;
    x ^= x >> 15;
    return x;
}

/* Multiples of 1/64 in [-1, 1): exact in f16, so a +0.5 poke is exactly 0.5. */
static double qs_unit(qs_kind kind, int layer, uint64_t row, uint64_t j, uint32_t seed) {
    const uint32_t h = qs_hash((uint32_t)kind + 1u, (uint32_t)(layer + 1), (uint32_t)row ^ (seed << 20), (uint32_t)j);
    return (double)((int)(h % 128u) - 64) / 64.0;
}

/* ROW and MTP values depend only on (kind, layer, row, j), so a shorter
 * payload is an exact prefix.  HEAD values depend on the seed. */
static double qs_synth_value(const qs_region *r, uint64_t row, uint64_t j, uint32_t seed,
                             const uint32_t *header) {
    switch (r->kind) {
    case QS_HEADER: return header[j];
    case QS_MTP_ROWS: return header[DS4_SESSION_PAYLOAD_U32_FIELDS];
    case QS_TOKENS: return qs_hash(1u, 0u, (uint32_t)row, 7u) % 1000u;
    case QS_PLE_PREV: return qs_hash(2u, seed, (uint32_t)j, 9u) % 1000u;
    case QS_MROPE: return 0.0;
    case QS_POS: return j < 3 ? (double)row : 0.0;
    default: break;
    }
    if (r->cls == QS_HEAD) return qs_unit(r->kind, r->layer, 0, j, seed);
    return qs_unit(r->kind, r->layer, row, j, 0);
}

static void qs_put_elem(uint8_t *p, qs_elem e, double v) {
    switch (e) {
    case QS_U32: payload_put_u32(p, (uint32_t)v); break;
    case QS_I32: payload_put_u32(p, (uint32_t)(int32_t)v); break;
    case QS_F16: {
        const uint16_t h = f32_to_f16((float)v);
        memcpy(p, &h, sizeof(h));
        break;
    }
    case QS_F32: {
        const float x = (float)v;
        memcpy(p, &x, sizeof(x));
        break;
    }
    }
}

/* A synthetic payload for the current shape, with optional value pokes. */
static FILE *qs_synth(uint32_t rows, uint32_t mtp_rows, uint32_t seed, const qs_poke *pokes, int n_pokes) {
    FILE *fp = tmpfile();
    if (!fp) return NULL;
    qs_layout l;
    qs_layout_build(rows, mtp_rows, &l);
    const uint32_t header[DS4_SESSION_PAYLOAD_U32_FIELDS + 1] = {
        DS4_SESSION_PAYLOAD_MAGIC, DS4_SESSION_PAYLOAD_VERSION, 64, 64, 64, 64,
        DS4_N_EMBD * DS4_N_HC, rows, DS4_N_LAYER, DS4_N_HEAD_DIM, DS4_N_INDEXER_HEAD_DIM,
        DS4_N_VOCAB, QS_PAYLOAD_TAG, mtp_rows,
    };
    for (int i = 0; i < l.n; i++) {
        const qs_region *r = &l.r[i];
        const uint32_t esz = qs_elem_bytes[r->elem];
        uint8_t *buf = xmalloc((size_t)r->row_bytes);
        for (uint64_t row = 0; row < r->rows; row++) {
            for (uint64_t j = 0; j < r->row_bytes / esz; j++) {
                double v = qs_synth_value(r, row, j, seed, header);
                for (int p = 0; p < n_pokes; p++) {
                    if (pokes[p].kind == r->kind && pokes[p].layer == r->layer &&
                        pokes[p].row == row && pokes[p].elem == j) v += pokes[p].delta;
                }
                qs_put_elem(buf + j * esz, r->elem, v);
            }
            if (fwrite(buf, 1, (size_t)r->row_bytes, fp) != r->row_bytes) {
                free(buf);
                fclose(fp);
                return NULL;
            }
        }
        free(buf);
    }
    if (fflush(fp) != 0) {
        fclose(fp);
        return NULL;
    }
    return fp;
}

static bool qs_synth_open(qs_payload *p, uint32_t rows, uint32_t mtp_rows, uint32_t seed,
                          const qs_poke *pokes, int n_pokes, char *err, size_t errlen) {
    p->fp = qs_synth(rows, mtp_rows, seed, pokes, n_pokes);
    if (!p->fp) {
        snprintf(err, errlen, "tmpfile write failed: %s", strerror(errno));
        return false;
    }
    if (qs_layout_read(p->fp, &p->l, err, errlen)) {
        qs_payload_close(p);
        return false;
    }
    return true;
}

static int qs_patch_u32(FILE *fp, uint64_t off, uint32_t v) {
    uint8_t b[4];
    payload_put_u32(b, v);
    return fseeko(fp, (off_t)off, SEEK_SET) != 0 || fwrite(b, 1, 4, fp) != 4 || fflush(fp) != 0;
}

/* Each corruption must make the parser refuse the file. */
static void qs_check_parse_failures(int *f) {
    char err[384], what[160];
    qs_layout l;
    const uint32_t rows = 23, mtp = 22;
    const uint64_t mtp_off = QS_HEADER_BYTES + rows * 4u + (uint64_t)DS4_N_VOCAB * 4u;
    const struct { const char *name; uint64_t off; uint32_t value; const char *expect; } patches[] = {
        {"bad magic", 0, 0x12345678u, "magic"},
        {"bad version", 4, 99u, "version"},
        {"bad family tag", 48, 0x51573801u, "family tag"},
        {"bad layer count", 32, 50u, "header shape"},
        {"mtp_rows > rows", mtp_off, rows + 1u, "exceeds rows"},
        {"mtp_rows 20 of 22", mtp_off, 20u, "layout mismatch"},
        /* Moves the mtp_rows read into the logits: any refusal will do. */
        {"rows + 1", 28, rows + 1u, ""},
    };
    for (size_t i = 0; i < sizeof(patches) / sizeof(patches[0]); i++) {
        FILE *fp = qs_synth(rows, mtp, 2, NULL, 0);
        err[0] = '\0';
        const bool refused = fp && !qs_patch_u32(fp, patches[i].off, patches[i].value) &&
                             qs_layout_read(fp, &l, err, sizeof(err)) != 0;
        snprintf(what, sizeof(what), "%s is refused with \"%s\" (got \"%s\")", patches[i].name,
                 patches[i].expect, err);
        qs_expect(f, refused && strstr(err, patches[i].expect), what);
        if (fp) fclose(fp);
    }
    for (int extra = -1; extra <= 1; extra += 2) {
        FILE *fp = qs_synth(rows, mtp, 2, NULL, 0);
        uint64_t bytes = 0;
        bool ok = fp && !qs_file_bytes(fp, &bytes, err, sizeof(err));
        if (ok && extra < 0) ok = ftruncate(fileno(fp), (off_t)(bytes - 1)) == 0;
        if (ok && extra > 0) ok = fseeko(fp, 0, SEEK_END) == 0 && fputc(0, fp) == 0 && fflush(fp) == 0;
        err[0] = '\0';
        ok = ok && qs_layout_read(fp, &l, err, sizeof(err)) != 0 && strstr(err, "layout mismatch");
        qs_expect(f, ok, extra < 0 ? "a file one byte short is a layout mismatch"
                                   : "a file one byte long is a layout mismatch");
        if (fp) fclose(fp);
    }
}

static void qs_check_prefix(int *f) {
    char err[384] = {0}, what[160];
    qs_payload a = {0}, b = {0};
    qs_prefix_result pr;
    if (!qs_synth_open(&a, 10, 0, 1, NULL, 0, err, sizeof(err)) ||
        !qs_synth_open(&b, 23, 22, 2, NULL, 0, err, sizeof(err))) {
        qs_expect(f, false, err);
        qs_payload_close(&a);
        return;
    }
    qs_expect(f, a.l.rows == 10 && a.l.mtp_rows == 0 && b.l.rows == 23 && b.l.mtp_rows == 22,
              "parser reads rows and mtp_rows");
    qs_expect(f, qs_compare_prefix(&a, &b, NULL, &pr, err, sizeof(err)) == 0, "prefix compare runs");
    qs_expect(f, pr.row_regions == 10 && pr.row_equal == 10 && pr.first_bad < 0,
              "untouched rows: all 10 ROW regions byte-equal");
    qs_expect(f, pr.head_regions == 16 && pr.head_differ == 15 && pr.mrope_equal,
              "HEAD regions differ except mrope");
    qs_payload_close(&b);

    const struct { const char *name; qs_poke pokes[2]; int n; qs_kind kind; int layer;
                   int64_t first; uint64_t rows; double max_abs; } cases[] = {
        {"K L3 row 7", {{QS_K, 3, 7, 0, 0.5}}, 1, QS_K, 3, 7, 1, 0.5},
        {"K L3 rows 7 and 9", {{QS_K, 3, 7, 0, 0.5}, {QS_K, 3, 9, 5, -0.25}}, 2, QS_K, 3, 7, 2, 0.5},
        {"IK L7 row 2", {{QS_IK, 7, 2, 3, 0.125}}, 1, QS_IK, 7, 2, 1, 0.125},
        {"block key L7 block 1", {{QS_BLOCK_KEYS, 7, 1, 0, 0.5}}, 1, QS_BLOCK_KEYS, 7, 1, 1, 0.5},
        {"token row 4", {{QS_TOKENS, -1, 4, 0, 1.0}}, 1, QS_TOKENS, -1, 4, 1, 1.0},
        {"pos row 9", {{QS_POS, -1, 9, 1, 3.0}}, 1, QS_POS, -1, 9, 1, 3.0},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        if (!qs_synth_open(&b, 23, 22, 2, cases[i].pokes, cases[i].n, err, sizeof(err))) {
            qs_expect(f, false, err);
            continue;
        }
        const int rc = qs_compare_prefix(&a, &b, NULL, &pr, err, sizeof(err));
        const qs_region *bad = pr.first_bad >= 0 ? &a.l.r[pr.first_bad] : NULL;
        snprintf(what, sizeof(what), "%s: reported region, first row %" PRId64 ", %" PRIu64 " rows, max %.4g",
                 cases[i].name, pr.first_bad_diff.first_diff_row, pr.first_bad_diff.diff_rows,
                 pr.first_bad_diff.max_abs);
        qs_expect(f, rc == 0 && bad && bad->kind == cases[i].kind && bad->layer == cases[i].layer &&
                     pr.row_equal == pr.row_regions - 1 &&
                     pr.first_bad_diff.first_diff_row == cases[i].first &&
                     pr.first_bad_diff.diff_rows == cases[i].rows &&
                     pr.first_bad_diff.max_abs == cases[i].max_abs, what);
        qs_payload_close(&b);
    }
    /* Rows past A's end and the block key A does not hold yet are not A's. */
    const qs_poke late[] = {{QS_K, 3, 15, 0, 0.5}, {QS_BLOCK_KEYS, 3, 2, 0, 0.5}, {QS_K, 8, 1, 0, 0.5}};
    if (qs_synth_open(&b, 23, 22, 2, late, 3, err, sizeof(err))) {
        qs_expect(f, qs_compare_prefix(&a, &b, NULL, &pr, err, sizeof(err)) == 0 &&
                     pr.row_equal == pr.row_regions,
                  "changes past A's rows, in block 2 (rows 8-11) and in the MTP block are ignored");
        qs_payload_close(&b);
    }
    qs_payload_close(&a);
}

static void qs_check_states(int *f) {
    char err[384] = {0}, what[200];
    qs_payload b = {0}, c = {0};
    qs_state_diff d;
    if (!qs_synth_open(&b, 23, 22, 2, NULL, 0, err, sizeof(err))) {
        qs_expect(f, false, err);
        return;
    }
    if (qs_synth_open(&c, 23, 22, 2, NULL, 0, err, sizeof(err))) {
        qs_expect(f, qs_compare_states(&b, &c, false, NULL, &d, err, sizeof(err)) == 0 && d.all_equal &&
                     d.max_rel == 0.0 && d.argmax_match && d.logits_max_abs == 0.0 && !d.mtp_sizes_differ,
                  "identical payloads compare byte-equal");
        qs_payload_close(&c);
    }
    if (qs_synth_open(&c, 23, 0, 2, NULL, 0, err, sizeof(err))) {
        qs_expect(f, qs_compare_states(&b, &c, false, NULL, &d, err, sizeof(err)) == 0 && d.all_equal &&
                     d.mtp_sizes_differ, "an MTP row-count difference is reported, not judged");
        qs_payload_close(&c);
    }
    const qs_poke head = {QS_LIN_STATE, 0, 0, 0, 0.5};
    if (qs_synth_open(&c, 23, 22, 2, &head, 1, err, sizeof(err))) {
        qs_layout l;
        qs_layout_build(23, 22, &l);
        double sum_sq = 0.0;
        const uint64_t n = l.r[4].bytes / 4u;   /* region 4 is lin_state L0 */
        for (uint64_t j = 0; j < n; j++) {
            const double v = qs_unit(QS_LIN_STATE, 0, 0, j, 2);
            sum_sq += v * v;
        }
        const double want = 0.5 / sqrt(sum_sq / (double)n);
        const int rc = qs_compare_states(&b, &c, false, NULL, &d, err, sizeof(err));
        snprintf(what, sizeof(what), "a HEAD change of 0.5 gives rel = 0.5/rms = %.6g (got %.6g)", want, d.max_rel);
        qs_expect(f, rc == 0 && l.r[4].kind == QS_LIN_STATE && !d.all_equal && d.argmax_match &&
                     fabs(d.max_rel - want) <= 1e-9 * want, what);
        qs_payload_close(&c);
    }
    const qs_poke logit = {QS_LOGITS, -1, 0, 5, 100.0};
    if (qs_synth_open(&c, 23, 22, 2, &logit, 1, err, sizeof(err))) {
        qs_expect(f, qs_compare_states(&b, &c, false, NULL, &d, err, sizeof(err)) == 0 && !d.argmax_match &&
                     d.logits_max_abs == 100.0, "a moved logits maximum is an argmax mismatch");
        qs_payload_close(&c);
    }
    if (qs_synth_open(&c, 10, 0, 1, NULL, 0, err, sizeof(err))) {
        qs_expect(f, qs_compare_states(&b, &c, false, NULL, &d, err, sizeof(err)) != 0,
                  "payloads with different row counts are refused");
        qs_payload_close(&c);
    }
    qs_payload_close(&b);
}

static void qs_check_config(int *f) {
    char err[256];
    qs_config c = qs_defaults;
    qs_expect(f, qs_validate(&c, 8192, err, sizeof(err)) == 0, "defaults are valid with chunk 8192");
    qs_expect(f, qs_decode_target(6002, 600) == 6602 && qs_decode_target(6000, 600) == 6601 &&
                 qs_decode_target(6001, 3) == 6005, "decode target never lands on a multiple of 4");
    c = qs_defaults; c.n0 = 6000;
    qs_expect(f, qs_validate(&c, 8192, err, sizeof(err)) != 0, "N0 multiple of 4 is refused");
    c = qs_defaults; c.n1 = 12000;
    qs_expect(f, qs_validate(&c, 8192, err, sizeof(err)) != 0, "N1 multiple of 4 is refused");
    c = qs_defaults; c.cut1 = 4000;
    qs_expect(f, qs_validate(&c, 8192, err, sizeof(err)) != 0, "cut multiple of 4 is refused");
    c = qs_defaults; c.cut1 = 3003;
    qs_expect(f, qs_validate(&c, 1001, err, sizeof(err)) != 0, "cut multiple of the chunk is refused");
    c = qs_defaults; c.cut2 = c.cut1;
    qs_expect(f, qs_validate(&c, 8192, err, sizeof(err)) != 0, "cut2 <= cut1 is refused");
    c = qs_defaults; c.cut2 = c.n1 + 1;
    qs_expect(f, qs_validate(&c, 8192, err, sizeof(err)) != 0, "cut2 >= N1 is refused");
    c = qs_defaults; c.ctx = 12003 + 64;
    qs_expect(f, qs_validate(&c, 8192, err, sizeof(err)) != 0, "N1 + continuation must fit the context");
    c = qs_defaults; c.cont = 0;
    qs_expect(f, qs_validate(&c, 8192, err, sizeof(err)) != 0, "an empty continuation is refused");
    const qs_rt_cuts rt = qs_rt_cuts_for(&qs_defaults);
    qs_expect(f, rt.a == 4001 && rt.b == 6303 && rt.n == 6602, "default RT cuts are 4001, 6303, 6602");
    c = qs_defaults; c.n0 = 7;
    qs_expect(f, qs_validate(&c, 8192, err, sizeof(err)) != 0, "RT refuses an N0 too short for its cuts");
    c.only = QS_ONLY_T5 | QS_ONLY_T6 | QS_ONLY_T7;
    qs_expect(f, qs_validate(&c, 8192, err, sizeof(err)) == 0, "that N0 is valid when RT does not run");
    unsigned only = 0;
    qs_expect(f, qs_parse_only("T5,T6,T7,RT", &only) == 0 && only == QS_ONLY_ALL, "--only of all four tests");
    qs_expect(f, qs_parse_only("RT", &only) == 0 && only == QS_ONLY_RT, "--only RT");
    qs_expect(f, qs_parse_only("T6", &only) == 0 && only == (QS_ONLY_T5 | QS_ONLY_T6), "--only T6 brings T5");
    qs_expect(f, qs_parse_only("T8", &only) != 0 && qs_parse_only("", &only) != 0 &&
                 qs_parse_only("RT,", &only) != 0 && qs_parse_only("R", &only) != 0,
              "--only refuses unknown and empty names");
}

/* The split's blob sizes against the payload parser, which follows the full
 * save region by region: a full save at n holds exactly the rows blob of
 * [0,n) and the head blob, less their headers, plus tokens and the MTP
 * block.  TOKEN, BLOCK and HEAD are literal sizes of this shape. */
static void qs_check_split_shape(int *f, uint64_t token, uint64_t block, uint64_t head, const char *shape) {
    static const uint32_t rows[] = {6002, 6603, 1, 4, 0, 23};
    char what[200];
    snprintf(what, sizeof(what), "%s: token row %" PRIu64 ", block %" PRIu64 ", head blob %" PRIu64 " bytes",
             shape, token, block, head);
    qs_expect(f, qwen4_split_token_bytes() == token && qwen4_split_block_bytes() == block &&
                 qwen4_head_blob_bytes() == head, what);
    snprintf(what, sizeof(what), "%s: headers of 40 and 36 bytes", shape);
    qs_expect(f, qwen4_rows_header_bytes() == 40 && qwen4_rows_blob_bytes(0, 0) == 40 &&
                 qwen4_head_host_bytes() == 36 + (uint64_t)DS4_N_VOCAB * 4u + 32u + 4u, what);
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
        const uint32_t n = rows[i];
        qs_layout l;
        uint64_t row_sum = 0, head_sum = 0;
        qs_layout_build(n, 0, &l);
        for (int k = 0; k < l.n; k++) {
            if (l.r[k].cls == QS_ROW && l.r[k].kind != QS_TOKENS) row_sum += l.r[k].bytes;
            if (l.r[k].cls == QS_HEAD) head_sum += l.r[k].bytes;
        }
        const uint64_t row_body = qwen4_rows_blob_bytes(0, n) - 40u, head_body = qwen4_head_blob_bytes() - 36u;
        snprintf(what, sizeof(what), "%s: rows [0,%u) body %" PRIu64 " = parser ROW regions %" PRIu64
                 ", head body %" PRIu64 " = HEAD regions %" PRIu64, shape, n, row_body, row_sum, head_body, head_sum);
        qs_expect(f, row_body == row_sum && head_body == head_sum, what);
        snprintf(what, sizeof(what), "%s: a full save of %u rows is the two blob bodies + header, tokens, MTP count",
                 shape, n);
        qs_expect(f, l.total == (uint64_t)QS_HEADER_BYTES + 4u * n + 4u + row_body + head_body, what);
    }
    snprintf(what, sizeof(what), "%s: rows [0,4001) + [4001,6303) + [6303,6602) = [0,6602) + 2 headers", shape);
    qs_expect(f, qwen4_rows_blob_bytes(0, 4001) + qwen4_rows_blob_bytes(4001, 6303) +
                 qwen4_rows_blob_bytes(6303, 6602) == qwen4_rows_blob_bytes(0, 6602) + 80u, what);
    snprintf(what, sizeof(what), "%s: rows [5,4) have no size", shape);
    qs_expect(f, qwen4_rows_blob_bytes(5, 4) == 0, what);
}

/* Block ranges, every 0 <= a <= b <= n <= 40: [0,a) [a,b) [b,n) hold n/4
 * blocks between them, a range starts at the blocks before it, and a range
 * holds block k exactly when k's last row 4k+3 is in it. */
static void qs_check_blocks(int *f) {
    int bad = 0;
    for (uint32_t n = 0; n <= 40; n++) {
        for (uint32_t a = 0; a <= n; a++) {
            for (uint32_t b = a; b <= n; b++) {
                if (qwen4_split_block_count(0, a) + qwen4_split_block_count(a, b) +
                    qwen4_split_block_count(b, n) != n / 4u ||
                    qwen4_split_block_first(a) != qwen4_split_block_count(0, a)) {
                    bad++;
                }
                const uint32_t first = qwen4_split_block_first(a), count = qwen4_split_block_count(a, b);
                for (uint32_t k = 0; k <= n / 4u + 1u; k++) {
                    const bool held = first <= k && k < first + count;
                    if (held != (a <= 4u * k + 3u && 4u * k + 3u < b)) bad++;
                }
            }
        }
    }
    char what[160];
    snprintf(what, sizeof(what), "block ranges compose and hold complete blocks only (%d bad cases)", bad);
    qs_expect(f, bad == 0, what);
}

/* N little-endian u32 FIELDS, cut to their first KEEP bytes, in a rewound
 * temporary file. */
static FILE *qs_u32_file(const uint32_t *fields, uint32_t n, size_t keep) {
    uint8_t raw[4u * DS4_QWEN4_ROWS_U32_FIELDS];
    if (n > DS4_QWEN4_ROWS_U32_FIELDS || keep > 4u * n) return NULL;
    for (uint32_t i = 0; i < n; i++) payload_put_u32(raw + 4u * i, fields[i]);
    FILE *fp = tmpfile();
    if (fp && (fwrite(raw, 1, keep, fp) != keep || fseek(fp, 0, SEEK_SET) != 0)) {
        fclose(fp);
        fp = NULL;
    }
    return fp;
}

/* qwen4_split_write_header writes exactly the shape fields and RANGE. */
static bool qs_writer_matches(uint32_t magic, const uint32_t *range, uint32_t n_range) {
    uint32_t want[DS4_QWEN4_ROWS_U32_FIELDS];
    uint8_t got[4u * DS4_QWEN4_ROWS_U32_FIELDS + 1u], expect[4u * DS4_QWEN4_ROWS_U32_FIELDS];
    char err[128];
    const uint32_t n = DS4_QWEN4_SPLIT_SHAPE_U32 + n_range;
    qwen4_split_shape(want, magic);
    for (uint32_t i = 0; i < n_range; i++) want[DS4_QWEN4_SPLIT_SHAPE_U32 + i] = range[i];
    for (uint32_t i = 0; i < n; i++) payload_put_u32(expect + 4u * i, want[i]);
    FILE *fp = tmpfile();
    if (!fp) return false;
    const bool ok = qwen4_split_write_header(fp, magic, range, n_range, err, sizeof(err)) == 0 &&
                    fseek(fp, 0, SEEK_SET) == 0 && fread(got, 1, sizeof(got), fp) == 4u * n &&
                    memcmp(got, expect, 4u * n) == 0;
    fclose(fp);
    return ok;
}

typedef enum { QS_READ_ROWS, QS_READ_HEAD } qs_read_kind;

/* Reads the first KEEP bytes of N FIELDS back as the header of rows
 * [from, to), or of the head at FROM, in a blob of BYTES.  0 on success,
 * when *left is the length after the header; else ERR says why. */
static int qs_read_split_header(qs_read_kind kind, const uint32_t *fields, uint32_t n, size_t keep,
                                uint32_t from, uint32_t to, uint64_t bytes, uint64_t *left,
                                char *err, size_t errlen) {
    FILE *fp = qs_u32_file(fields, n, keep);
    err[0] = '\0';
    if (!fp) {
        snprintf(err, errlen, "tmpfile failed");
        return 1;
    }
    *left = bytes;
    const int rc = kind == QS_READ_ROWS ? qwen4_rows_read_header(fp, from, to, bytes, left, err, errlen)
                                        : qwen4_head_read_header(fp, from, bytes, left, err, errlen);
    fclose(fp);
    return rc;
}

/* The read is refused and the error names WANT. */
static void qs_expect_header_refused(int *f, qs_read_kind kind, const uint32_t *fields, uint32_t n, size_t keep,
                                     uint32_t from, uint32_t to, uint64_t bytes, const char *want,
                                     const char *what) {
    char err[256], line[400];
    uint64_t left = 0;
    const int rc = qs_read_split_header(kind, fields, n, keep, from, to, bytes, &left, err, sizeof(err));
    snprintf(line, sizeof(line), "%s is refused with \"%s\" (got rc %d, \"%s\")", what, want, rc, err);
    qs_expect(f, rc != 0 && strstr(err, want) != NULL, line);
}

/* Blob headers on synthetic files: each field, the length, the range or
 * position, the kind and the shape are checked. */
static void qs_check_split_headers(int *f) {
    static const char *const field_error[DS4_QWEN4_ROWS_U32_FIELDS] = {
        "not a Qwen3.8 state blob of this kind", "unsupported Qwen3.8 state blob version",
        "different model family or shape", "different model family or shape", "different model family or shape",
        "different model family or shape", "different model family or shape", "different model family or shape",
        "holds rows", "holds rows",
    };
    const ds4_shape saved = g_ds4_shape;
    uint32_t rows[DS4_QWEN4_ROWS_U32_FIELDS], head[DS4_QWEN4_HEAD_U32_FIELDS], mini[DS4_QWEN4_ROWS_U32_FIELDS];
    const uint32_t range[2] = {5, 13}, pos = 7;
    char err[256], what[160];
    uint64_t left = 0;
    g_ds4_shape = DS4_SHAPE_QWEN4_MINI;
    qwen4_split_shape(mini, DS4_QWEN4_ROWS_MAGIC);
    mini[8] = range[0];
    mini[9] = range[1];
    g_ds4_shape = DS4_SHAPE_QWEN4_EXP;
    qwen4_split_shape(rows, DS4_QWEN4_ROWS_MAGIC);
    rows[8] = range[0];
    rows[9] = range[1];
    qwen4_split_shape(head, DS4_QWEN4_HEAD_MAGIC);
    head[8] = pos;
    const uint64_t rb = qwen4_rows_blob_bytes(range[0], range[1]), hb = qwen4_head_blob_bytes();

    qs_expect(f, qs_writer_matches(DS4_QWEN4_ROWS_MAGIC, range, 2) && qs_writer_matches(DS4_QWEN4_HEAD_MAGIC, &pos, 1),
              "the header writer writes the shape fields, then the range or position");
    qs_expect(f, qs_read_split_header(QS_READ_ROWS, rows, 10, 40, 5, 13, rb, &left, err, sizeof(err)) == 0 &&
                 left == rb - 40u, "a rows header [5,13) reads back and leaves the body length");
    for (uint32_t i = 0; i < DS4_QWEN4_ROWS_U32_FIELDS; i++) {
        uint32_t bad[DS4_QWEN4_ROWS_U32_FIELDS];
        memcpy(bad, rows, sizeof(bad));
        bad[i] ^= 1u;
        snprintf(what, sizeof(what), "rows header field %u changed", i);
        qs_expect_header_refused(f, QS_READ_ROWS, bad, 10, 40, 5, 13, rb, field_error[i], what);
    }
    qs_expect_header_refused(f, QS_READ_ROWS, rows, 10, 40, 5, 13, rb - 1u, "does not match rows", "rows length - 1");
    qs_expect_header_refused(f, QS_READ_ROWS, rows, 10, 40, 5, 13, rb + 1u, "does not match rows", "rows length + 1");
    qs_expect_header_refused(f, QS_READ_ROWS, rows, 10, 40, 13, 5, rb, "does not match rows", "rows [13,5)");
    qs_expect_header_refused(f, QS_READ_ROWS, rows, 10, 39, 5, 13, rb, "failed to read", "a cut rows header");
    qs_expect_header_refused(f, QS_READ_ROWS, head, 9, 36, 7, 7, qwen4_rows_blob_bytes(7, 7),
                             "of this kind", "a head header read as rows");
    qs_expect(f, memcmp(mini + 3, rows + 3, 5 * sizeof(uint32_t)) != 0, "the two shapes differ in a header field");
    qs_expect_header_refused(f, QS_READ_ROWS, mini, 10, 40, 5, 13, rb, "different model family or shape",
                             "a mini rows header read by the Flash shape");

    qs_expect(f, qs_read_split_header(QS_READ_HEAD, head, 9, 36, pos, 0, hb, &left, err, sizeof(err)) == 0 &&
                 left == hb - 36u, "a head header at 7 reads back and leaves the body length");
    qs_expect_header_refused(f, QS_READ_HEAD, head, 9, 36, pos + 1u, 0, hb, "is for position 7, not 8",
                             "a head of another position");
    qs_expect_header_refused(f, QS_READ_HEAD, head, 9, 36, pos, 0, hb + 1u, "head blob of", "head length + 1");
    qs_expect_header_refused(f, QS_READ_HEAD, head, 9, 35, pos, 0, hb, "failed to read", "a cut head header");
    qs_expect_header_refused(f, QS_READ_HEAD, rows, 10, 40, 5, 0, hb, "of this kind", "a rows header read as a head");
    g_ds4_shape = saved;
}

static void qs_sha256_hex(const void *data, size_t n, size_t step, char hex[65]) {
    ds4_sha256 sha;
    uint8_t out[32];
    const uint8_t *p = data;
    ds4_sha256_init(&sha);
    for (size_t at = 0; at < n; at += step) ds4_sha256_update(&sha, p + at, n - at < step ? n - at : step);
    ds4_sha256_final(&sha, out);
    for (int i = 0; i < 32; i++) snprintf(hex + 2 * i, 3, "%02x", out[i]);
}

/* FIPS 180-4 test vectors, whole and in odd-sized updates. */
static void qs_check_sha256(int *f) {
    static const struct { const char *msg, *hex; } vectors[] = {
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
    };
    static const char *const million_a = "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";
    static const size_t short_steps[] = {1, 3, 64};
    static const size_t steps[] = {1, 3, 63, 64, 65, 1000000};
    char hex[65], what[160];
    for (size_t i = 0; i < sizeof(vectors) / sizeof(vectors[0]); i++) {
        for (size_t k = 0; k < sizeof(short_steps) / sizeof(short_steps[0]); k++) {
            qs_sha256_hex(vectors[i].msg, strlen(vectors[i].msg), short_steps[k], hex);
            snprintf(what, sizeof(what), "SHA-256 of \"%.8s...\" in updates of %zu", vectors[i].msg, short_steps[k]);
            qs_expect(f, strcmp(hex, vectors[i].hex) == 0, what);
        }
    }
    char *a = xmalloc(1000000);
    memset(a, 'a', 1000000);
    for (size_t k = 0; k < sizeof(steps) / sizeof(steps[0]); k++) {
        qs_sha256_hex(a, 1000000, steps[k], hex);
        snprintf(what, sizeof(what), "SHA-256 of a million 'a' in updates of %zu", steps[k]);
        qs_expect(f, strcmp(hex, million_a) == 0, what);
    }
    free(a);
}

/* With no supported session every split call errors and changes nothing. */
static void qs_check_unsupported(int *f) {
    char err[256] = {0};
    uint8_t id[32];
    ds4_row_cursor c = {0};
    const ds4_row_cursor from = {0}, to = {4};
    int rc = 0;
    qs_expect(f, !ds4_session_row_split_supported(NULL) && ds4_session_row_cursor(NULL, &c) != 0 &&
                 ds4_session_rows_bytes(NULL, from, to) == 0 && ds4_session_head_bytes(NULL) == 0 &&
                 ds4_session_row_bytes_per_token(NULL) == 0,
              "no session: no split, no cursor, no sizes");
    rc += ds4_session_save_rows(NULL, NULL, from, to, err, sizeof(err)) == 1 && !strcmp(err, DS4_ROW_SPLIT_UNSUPPORTED);
    rc += ds4_session_save_head(NULL, NULL, err, sizeof(err)) == 1 && !strcmp(err, DS4_ROW_SPLIT_UNSUPPORTED);
    rc += ds4_session_load_rows_begin(NULL, err, sizeof(err)) == 1 && !strcmp(err, DS4_ROW_SPLIT_UNSUPPORTED);
    rc += ds4_session_load_rows(NULL, NULL, from, to, 0, err, sizeof(err)) == 1 &&
          !strcmp(err, DS4_ROW_SPLIT_UNSUPPORTED);
    rc += ds4_session_load_head(NULL, NULL, 0, NULL, 0, err, sizeof(err)) == 1 &&
          !strcmp(err, DS4_ROW_SPLIT_UNSUPPORTED);
    qs_expect(f, rc == 5, "no session: each save and load errors as unsupported");
    qs_expect(f, ds4_engine_state_identity(NULL, id, err, sizeof(err)) != 0, "no engine: no state identity");
}

static int qs_self_check(void) {
    int failures = 0;
    g_ds4_shape = DS4_SHAPE_QWEN4_EXP;
    qs_check_layout_shape(&failures, qs_exp_total, 36, 12, "Qwen3.8 Flash");
    qs_check_split_shape(&failures, 16 + 12 * 2560, 12 * 256,
                         36 + 993280 + 36 * (3145728 + 122880) + 368640 + 32 + 4, "Qwen3.8 Flash");
    g_ds4_shape = DS4_SHAPE_QWEN4_MINI;
    qs_check_layout_shape(&failures, qs_mini_total, 6, 2, "Qwen3.8 mini");
    qs_check_split_shape(&failures, 16 + 2 * 384, 2 * 64, 36 + 993280 + 6 * (24576 + 3840) + 9216 + 32 + 4,
                         "Qwen3.8 mini");
    qs_check_blocks(&failures);
    qs_check_split_headers(&failures);
    qs_check_sha256(&failures);
    qs_check_unsupported(&failures);
    qs_check_parse_failures(&failures);
    qs_check_prefix(&failures);
    qs_check_states(&failures);
    qs_check_config(&failures);
    qs_expect(&failures, QS_PAYLOAD_TAG == DS4_QWEN4_PAYLOAD_TAG, "family tag matches the engine's");
    printf("self-check %s: %d failure%s (%s build)\n", failures ? "FAILED" : "OK", failures,
           failures == 1 ? "" : "s", QS_GPU_BUILD ? "GPU" : "CPU-only");
    return failures ? 1 : 0;
}

int main(int argc, char **argv) {
    qs_config cfg;
    const int rc = qs_parse_args(argc, argv, &cfg);
    if (rc != 0) return rc;
    if (cfg.self_check) return qs_self_check();
    if (!QS_GPU_BUILD) {
        fprintf(stderr, "built without GPU support: only --self-check runs here\n");
        return 2;
    }
    return qs_run_all(&cfg);
}
