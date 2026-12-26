/* Filter a Nasdaq Canada / CHI-X Canada (CXC) CHIXMD text capture (stdin, uncompressed, one message per line) to the
 * order-book messages of chosen symbols, as the same fixed 40-byte records tools/itch_filter writes, so that
 * tools/itch_to_lobster.py rebuilds the books (no --epoch: time stamps are ns after midnight, Toronto = New York time).
 *   zcat 09042020_000008977X.CXC.chixmd.gz | tools/chix_filter RY TD SHOP ... > day.bin 2> day.log
 *   zcat ... | tools/chix_filter -stats > /dev/null 2> stats.tsv      (per-symbol activity for every symbol)
 * Field layout (ASCII, numbers right-justified and space-filled; offsets from 0). The Nasdaq Canada specifications
 * could not be downloaded from the cluster; the Add Order layout is the one in Nasdaq Canada's GLIMPSE 1.0
 * specification (same formats as CHIXMMD), the others were read off the data and are checked by the counters below
 * (every execution / cancel must hit a live order with enough shares; tools/itch_to_lobster.py adds book checks).
 *   all       0-7 time stamp, ms after midnight      8 message type
 *   A  (48)   9-17 order ref  18 side B/S  19-24 shares  25-34 symbol  35-44 price (1e-4 C$)  45-47 broker
 *   E  (49)   9-17 order ref  18-23 executed shares  24-32 match number  33-41 contra order ref  43-48 brokers
 *   X  (24)   9-17 order ref  18-23 cancelled shares
 *   P  (72)   9-17 order ref (0)  18 side  19-24 shares  25-34 symbol  35-44 price  45-53 match number   (hidden trade)
 *   p  (85)   long trade: 19-28 shares  29-38 symbol  39-50 price (1e-6?)  -- counted only (a handful per day)
 *   H  (22)   9-18 symbol  19 status (T trading, H halted)  20-21 other flags
 *   B  (18)   9-17 match number (broken trade) -- counted only     S (10) system event, counted only
 * Record: u8 type, u8 side, u16 symbol index, u32 shares, u64 ts (ns after midnight), u64 ref, u64 ref2 (match
 * number for E/P), u32 price (1e-4 C$), u8 flag, 3 pad. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma pack(push, 1)
typedef struct { uint8_t type, side; uint16_t sym; uint32_t shares; uint64_t ts, ref, ref2; uint32_t price; uint8_t flag, pad[3]; } rec_t;
#pragma pack(pop)

#define MAXSYM 8192
static char symname[MAXSYM][11];
static int nsym = 0, nkeep = 0;
static int keep_idx[MAXSYM];                 /* symbol table index -> output index, or -1 */
static uint64_t st_add[MAXSYM], st_x[MAXSYM], st_e[MAXSYM], st_esh[MAXSYM], st_p[MAXSYM], st_psh[MAXSYM];
static double st_eval[MAXSYM], st_pval[MAXSYM];

static uint64_t num(const char *s, int n) { uint64_t v = 0; for (int i = 0; i < n; i++) if (s[i] >= '0' && s[i] <= '9') v = v * 10 + (uint64_t)(s[i] - '0'); return v; }

#define HSZ 32768                               /* open-addressing hash of the raw 10-byte symbol field */
static char hkey[HSZ][10]; static int hval[HSZ]; static int hinit = 0;
static int sym_id(const char *s, int stats) {      /* 10-char space-padded symbol -> table index */
    if (!hinit) { for (int i = 0; i < HSZ; i++) hval[i] = -1; hinit = 1; }
    uint32_t h = 2166136261u; for (int i = 0; i < 10; i++) h = (h ^ (uint8_t)s[i]) * 16777619u;
    for (uint32_t j = h & (HSZ - 1);; j = (j + 1) & (HSZ - 1)) {
        if (hval[j] < 0) {
            if (nsym >= MAXSYM) return -1;
            memcpy(hkey[j], s, 10); hval[j] = nsym;
            char k[11]; int n = 10; memcpy(k, s, 10); while (n > 0 && k[n - 1] == ' ') n--; k[n] = 0;
            strcpy(symname[nsym], k); keep_idx[nsym] = -1; (void)stats;
            return nsym++;
        }
        if (memcmp(hkey[j], s, 10) == 0) return hval[j];
    }
}

/* per order ref (refs are day-unique numbers below ~2^28): symbol table index + 1 (0 = none), side, price, shares */
static uint32_t cap = 0; static uint16_t *o_sym; static uint8_t *o_side; static uint32_t *o_px, *o_sh;
static void grow(uint64_t ref) {
    if (ref < cap) return;
    uint32_t nc = cap ? cap : (1u << 27); while (nc <= ref) nc *= 2;
    o_sym = realloc(o_sym, (size_t)nc * 2); o_side = realloc(o_side, nc); o_px = realloc(o_px, (size_t)nc * 4); o_sh = realloc(o_sh, (size_t)nc * 4);
    if (!o_sym || !o_side || !o_px || !o_sh) { fprintf(stderr, "out of memory\n"); exit(2); }
    memset(o_sym + cap, 0, (size_t)(nc - cap) * 2); memset(o_sh + cap, 0, (size_t)(nc - cap) * 4);
    cap = nc;
}

int main(int argc, char **argv) {
    int stats = argc > 1 && strcmp(argv[1], "-stats") == 0;
    for (int i = 1 + stats; i < argc; i++) { char pad[10]; memset(pad, ' ', 10); memcpy(pad, argv[i], strlen(argv[i]) > 10 ? 10 : strlen(argv[i])); int id = sym_id(pad, 0); keep_idx[id] = nkeep++; }
    static char line[512], obuf[1 << 22], ibuf[1 << 22];
    setvbuf(stdout, obuf, _IOFBF, sizeof obuf); setvbuf(stdin, ibuf, _IOFBF, sizeof ibuf);
    uint64_t cnt[256] = {0}, n_out = 0, badlen = 0, unknown_ref = 0, over_sh = 0, reused_ref = 0, nonmono = 0, last_ts = 0;
    while (fgets(line, sizeof line, stdin)) {
        int len = (int)strlen(line); while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (len < 9) { badlen++; continue; }
        uint8_t t = (uint8_t)line[8]; cnt[t]++;
        uint64_t ts = num(line, 8) * 1000000ull;
        if (ts < last_ts) nonmono++;
        last_ts = ts;
        rec_t r; memset(&r, 0, sizeof r); r.type = t; r.ts = ts; int out = -1;
        if (t == 'A') {
            if (len != 48) { badlen++; continue; }
            uint64_t ref = num(line + 9, 9); int id = sym_id(line + 25, stats); if (id < 0) continue;
            grow(ref); if (o_sym[ref] && o_sh[ref]) reused_ref++;
            o_sym[ref] = (uint16_t)(id + 1); o_side[ref] = (uint8_t)line[18]; o_px[ref] = (uint32_t)num(line + 35, 10); o_sh[ref] = (uint32_t)num(line + 19, 6);
            st_add[id]++;
            r.side = o_side[ref]; r.shares = o_sh[ref]; r.ref = ref; r.price = o_px[ref]; out = keep_idx[id];
        } else if (t == 'E' || t == 'X') {
            if ((t == 'E' && len != 49) || (t == 'X' && len != 24)) { badlen++; continue; }
            uint64_t ref = num(line + 9, 9); uint32_t sh = (uint32_t)num(line + 18, 6);
            if (ref >= cap || !o_sym[ref]) { unknown_ref++; continue; }
            int id = o_sym[ref] - 1;
            if (sh > o_sh[ref]) over_sh++;
            o_sh[ref] = sh > o_sh[ref] ? 0 : o_sh[ref] - sh;
            if (t == 'E') { st_e[id]++; st_esh[id] += sh; st_eval[id] += sh * (o_px[ref] / 1e4); r.ref2 = num(line + 24, 9); } else st_x[id]++;
            r.side = o_side[ref]; r.shares = sh; r.ref = ref; r.price = o_px[ref]; out = keep_idx[id];
        } else if (t == 'P') {
            if (len != 72) { badlen++; continue; }
            int id = sym_id(line + 25, stats); if (id < 0) continue;
            r.side = (uint8_t)line[18]; r.shares = (uint32_t)num(line + 19, 6); r.price = (uint32_t)num(line + 35, 10); r.ref2 = num(line + 45, 9);
            st_p[id]++; st_psh[id] += r.shares; st_pval[id] += r.shares * (r.price / 1e4); out = keep_idx[id];
        } else if (t == 'H') {
            if (len != 22) { badlen++; continue; }
            int id = sym_id(line + 9, stats); if (id < 0) continue;
            r.flag = (uint8_t)line[19]; out = keep_idx[id];
        }
        if (out >= 0) { r.sym = (uint16_t)out; fwrite(&r, sizeof r, 1, stdout); n_out++; }
    }
    fflush(stdout);
    uint64_t resting = 0; for (uint32_t i = 0; i < cap; i++) if (o_sym[i] && o_sh[i]) resting++;
    fprintf(stderr, "LINES A=%lu E=%lu X=%lu P=%lu p=%lu H=%lu B=%lu S=%lu KEPT %lu BADLEN %lu UNKNOWN_REF %lu OVER_SHARES %lu REUSED_REF %lu NONMONOTONIC_TS %lu RESTING_AT_END %lu SYMBOLS %d\n",
            cnt['A'], cnt['E'], cnt['X'], cnt['P'], cnt['p'], cnt['H'], cnt['B'], cnt['S'], n_out, badlen, unknown_ref, over_sh, reused_ref, nonmono, resting, nsym);
    if (stats) {
        fprintf(stderr, "symbol\tadds\tcancels\texecs\texec_shares\texec_value_cad\thidden_trades\thidden_shares\thidden_value_cad\n");
        for (int i = 0; i < nsym; i++) if (st_add[i] || st_p[i])
            fprintf(stderr, "%s\t%lu\t%lu\t%lu\t%lu\t%.0f\t%lu\t%lu\t%.0f\n", symname[i], st_add[i], st_x[i], st_e[i], st_esh[i], st_eval[i], st_p[i], st_psh[i], st_pval[i]);
    }
    return 0;
}
