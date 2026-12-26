/* Filter a Nasdaq TotalView-ITCH 5.0 stream (stdin, uncompressed, 2-byte length-prefixed messages) to the
 * order-book messages of chosen symbols, as fixed 40-byte little-endian records on stdout.
 *   zcat S121225-v50.txt.gz | tools/itch_filter AAPL MSFT ... > day.bin 2> day.log
 * Record: u8 type, u8 side, u16 symbol index (argument order), u32 shares, u64 ts (ns after midnight),
 *         u64 ref, u64 ref2 (new ref for U, match number for E/C/P/Q), u32 price (1e-4 $), u8 flag, 3 pad.
 * Types kept: A F (add), E C (execute), X (cancel), D (delete), U (replace), P (hidden trade), Q (cross),
 *             H (trading action; flag = trading state).   stderr: symbol -> locate map and message counts.
 * Message layouts: Nasdaq TotalView-ITCH 5.0 specification. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint16_t be16(const uint8_t *p) { return (uint16_t)(p[0] << 8 | p[1]); }
static inline uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }
static inline uint64_t be48(const uint8_t *p) { return (uint64_t)be16(p) << 32 | be32(p + 2); }
static inline uint64_t be64(const uint8_t *p) { return (uint64_t)be32(p) << 32 | be32(p + 4); }

#pragma pack(push, 1)
typedef struct { uint8_t type, side; uint16_t sym; uint32_t shares; uint64_t ts, ref, ref2; uint32_t price; uint8_t flag, pad[3]; } rec_t;
#pragma pack(pop)

int main(int argc, char **argv) {
    int nsym = argc - 1;
    int16_t *loc2sym = malloc(65536 * sizeof(int16_t));
    memset(loc2sym, 0xff, 65536 * sizeof(int16_t));
    static uint8_t buf[1 << 16];
    static char obuf[1 << 22], ibuf[1 << 22];
    setvbuf(stdout, obuf, _IOFBF, sizeof obuf);
    setvbuf(stdin, ibuf, _IOFBF, sizeof ibuf);
    uint64_t n_all = 0, n_out = 0, counts[256] = {0};
    uint8_t lenb[2];
    while (fread(lenb, 1, 2, stdin) == 2) {
        unsigned len = be16(lenb);
        if (len == 0 || fread(buf, 1, len, stdin) != len) break;
        n_all++;
        uint8_t t = buf[0];
        counts[t]++;
        uint16_t loc = be16(buf + 1);
        if (t == 'R') {                                   /* stock directory: symbol at offset 11, 8 chars */
            char s[9]; memcpy(s, buf + 11, 8); s[8] = 0;
            for (int i = 7; i >= 0 && s[i] == ' '; i--) s[i] = 0;
            for (int i = 0; i < nsym; i++)
                if (strcmp(s, argv[i + 1]) == 0) { loc2sym[loc] = (int16_t)i; fprintf(stderr, "SYMBOL %s locate %u\n", s, loc); }
            continue;
        }
        int16_t si = loc2sym[loc];
        if (si < 0) continue;
        rec_t r; memset(&r, 0, sizeof r);
        r.type = t; r.sym = (uint16_t)si; r.ts = be48(buf + 5);
        switch (t) {
        case 'A': case 'F': r.ref = be64(buf + 11); r.side = buf[19]; r.shares = be32(buf + 20); r.price = be32(buf + 32); break;
        case 'E': r.ref = be64(buf + 11); r.shares = be32(buf + 19); r.ref2 = be64(buf + 23); break;
        case 'C': r.ref = be64(buf + 11); r.shares = be32(buf + 19); r.ref2 = be64(buf + 23); r.flag = buf[31]; r.price = be32(buf + 32); break;
        case 'X': r.ref = be64(buf + 11); r.shares = be32(buf + 19); break;
        case 'D': r.ref = be64(buf + 11); break;
        case 'U': r.ref = be64(buf + 11); r.ref2 = be64(buf + 19); r.shares = be32(buf + 27); r.price = be32(buf + 31); break;
        case 'P': r.ref = be64(buf + 11); r.side = buf[19]; r.shares = be32(buf + 20); r.price = be32(buf + 32); r.ref2 = be64(buf + 36); break;
        case 'Q': { uint64_t sh = be64(buf + 11); r.shares = sh > 0xffffffffu ? 0xffffffffu : (uint32_t)sh;
                    r.price = be32(buf + 27); r.ref2 = be64(buf + 31); r.flag = buf[39]; break; }
        case 'H': r.flag = buf[19]; break;
        default: continue;
        }
        fwrite(&r, sizeof r, 1, stdout);
        n_out++;
    }
    fprintf(stderr, "MESSAGES %llu KEPT %llu\n", (unsigned long long)n_all, (unsigned long long)n_out);
    for (int c = 0; c < 256; c++) if (counts[c]) fprintf(stderr, "COUNT %c %llu\n", c, (unsigned long long)counts[c]);
    return 0;
}
