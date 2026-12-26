/* Filter an IEX DEEP+ capture (pcapng or pcap on stdin, uncompressed; IEX-TP v1, message protocol 0x8005) to the
 * order-book messages of chosen symbols, as the same fixed 40-byte records tools/itch_filter writes, so that
 * tools/itch_to_lobster.py rebuilds the books (use its --epoch option: time stamps are ns since the POSIX epoch).
 *   zcat 20261110_IEXTP1_DPLS1.0.pcap.gz | tools/iex_filter AAPL MSFT ... > day.bin 2> day.log
 * Mapping (IEX DEEP+ specification v1.06 -> record type):
 *   a Add Order -> A      M Order Modify -> M (shares = new total size, price = new price, flag = modify flags)
 *   R Order Delete -> D   L Order Executed -> E      T Trade (hidden) -> P      C Clear Book -> K
 *   H Trading Status -> H (flag = status)
 * Record: u8 type, u8 side ('B'/'S'), u16 symbol index, u32 shares, u64 ts, u64 ref, u64 ref2 (trade id),
 *         u32 price (1e-4 $), u8 flag, 3 pad. All IEX fields are little endian. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma pack(push, 1)
typedef struct { uint8_t type, side; uint16_t sym; uint32_t shares; uint64_t ts, ref, ref2; uint32_t price; uint8_t flag, pad[3]; } rec_t;
#pragma pack(pop)

static inline uint16_t le16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t le32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t le64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

static int nsym;
static uint64_t symkey[256];
static uint64_t n_pkt = 0, n_msg = 0, n_out = 0, n_gap = 0, counts[256], next_seq = 0;

static int find_sym(const uint8_t *p) {
    uint64_t k = le64(p);
    for (int i = 0; i < nsym; i++) if (symkey[i] == k) return i;
    return -1;
}

static void packet(const uint8_t *d, uint32_t len) {
    uint32_t off = 0;
    for (uint32_t o = 42; o <= 50 && o + 40 <= len; o += 4)           /* Ethernet + IPv4 + UDP, optional VLAN tags */
        if (d[o] == 1 && d[o + 1] == 0 && d[o + 2] == 0x05 && d[o + 3] == 0x80) { off = o; break; }
    if (!off) return;
    n_pkt++;
    const uint8_t *h = d + off;
    uint16_t plen = le16(h + 12), cnt = le16(h + 14);
    uint64_t seq = le64(h + 24);
    if (cnt) { if (next_seq && seq > next_seq) n_gap += seq - next_seq; if (seq + cnt > next_seq) next_seq = seq + cnt; }
    const uint8_t *p = h + 40;
    size_t available = len - off - 40;
    const uint8_t *end = p + (plen < available ? plen : available);
    for (int i = 0; i < cnt && end - p >= 2; i++) {
        uint16_t ml = le16(p); const uint8_t *m = p + 2;
        if (ml > end - m || ml < 10) break;
        p = m + ml;
        n_msg++;
        uint8_t t = m[0];
        counts[t]++;
        if (ml < 18) continue;
        int si;
        rec_t r; memset(&r, 0, sizeof r);
        r.ts = le64(m + 2);
        switch (t) {
        case 'a': if (ml < 38 || (si = find_sym(m + 10)) < 0) continue;
                  r.type = 'A'; r.side = m[1] == '8' ? 'B' : 'S'; r.ref = le64(m + 18); r.shares = le32(m + 26); r.price = (uint32_t)le64(m + 30); break;
        case 'M': if (ml < 38 || (si = find_sym(m + 10)) < 0) continue;
                  r.type = 'M'; r.flag = m[1]; r.ref = le64(m + 18); r.shares = le32(m + 26); r.price = (uint32_t)le64(m + 30); break;
        case 'R': if (ml < 26 || (si = find_sym(m + 10)) < 0) continue;
                  r.type = 'D'; r.ref = le64(m + 18); break;
        case 'L': if (ml < 46 || (si = find_sym(m + 10)) < 0) continue;
                  r.type = 'E'; r.flag = m[1]; r.ref = le64(m + 18); r.shares = le32(m + 26); r.price = (uint32_t)le64(m + 30); r.ref2 = le64(m + 38); break;
        case 'T': if (ml < 38 || (si = find_sym(m + 10)) < 0) continue;
                  r.type = 'P'; r.flag = m[1]; r.shares = le32(m + 18); r.price = (uint32_t)le64(m + 22); r.ref2 = le64(m + 30); break;
        case 'C': if ((si = find_sym(m + 10)) < 0) continue;
                  r.type = 'K'; break;
        case 'H': if ((si = find_sym(m + 10)) < 0) continue;
                  r.type = 'H'; r.flag = m[1]; break;
        default: continue;
        }
        r.sym = (uint16_t)si;
        fwrite(&r, sizeof r, 1, stdout);
        n_out++;
    }
}

int main(int argc, char **argv) {
    nsym = argc - 1;
    if ((size_t)nsym > sizeof(symkey) / sizeof(symkey[0])) return 2;
    for (int i = 0; i < nsym; i++) { char s[9] = "        "; memcpy(s, argv[i + 1], strlen(argv[i + 1]) > 8 ? 8 : strlen(argv[i + 1])); memcpy(&symkey[i], s, 8); }
    static char obuf[1 << 22], ibuf[1 << 22];
    setvbuf(stdout, obuf, _IOFBF, sizeof obuf);
    setvbuf(stdin, ibuf, _IOFBF, sizeof ibuf);
    size_t cap = 1 << 20; uint8_t *buf = malloc(cap);
    if (!buf) return 1;
    uint8_t h[24];
    if (fread(h, 1, 8, stdin) != 8) return 1;
    if (le32(h) == 0x0a0d0d0a) {                                       /* pcapng: blocks of (type, length, body, length) */
        uint32_t type = le32(h), tot = le32(h + 4);
        for (;;) {
            if (tot < 12 || tot > (1u << 26)) { fprintf(stderr, "BAD BLOCK length %u\n", tot); return 1; }
            if (tot - 8 > cap) { cap = tot; buf = realloc(buf, cap); if (!buf) return 1; }
            if (fread(buf, 1, tot - 8, stdin) != tot - 8 || le32(buf + tot - 12) != tot) return 1;
            if (type == 6) {
                if (tot < 32) return 1;
                uint32_t cl = le32(buf + 12);
                if (cl > tot - 32) return 1;
                packet(buf + 20, cl);
            }
            else if (type == 3 && tot >= 16) packet(buf + 4, tot - 16);  /* simple packet block */
            size_t bytes = fread(h, 1, 8, stdin);
            if (bytes == 0 && feof(stdin)) break;
            if (bytes != 8) return 1;
            type = le32(h); tot = le32(h + 4);
        }
    } else if (le32(h) == 0xa1b2c3d4 || le32(h) == 0xa1b23c4d) {        /* classic pcap */
        if (fread(h + 8, 1, 16, stdin) != 16) return 1;
        uint8_t ph[16];
        size_t bytes;
        while ((bytes = fread(ph, 1, sizeof ph, stdin)) == sizeof ph) {
            uint32_t cl = le32(ph + 8);
            if (cl > le32(h + 16)) return 1;
            if (cl > cap) { cap = cl; buf = realloc(buf, cap); if (!buf) return 1; }
            if (fread(buf, 1, cl, stdin) != cl) return 1;
            packet(buf, cl);
        }
        if (bytes != 0) return 1;
    } else { fprintf(stderr, "UNKNOWN CAPTURE FORMAT\n"); return 2; }
    if (ferror(stdin) || fflush(stdout) != 0 || ferror(stdout)) return 1;
    free(buf);
    fprintf(stderr, "PACKETS %llu MESSAGES %llu KEPT %llu SEQUENCE_GAPS %llu\n", (unsigned long long)n_pkt,
            (unsigned long long)n_msg, (unsigned long long)n_out, (unsigned long long)n_gap);
    for (int c = 0; c < 256; c++) if (counts[c]) fprintf(stderr, "COUNT %c %llu\n", c, (unsigned long long)counts[c]);
    return 0;
}
