/* Per-symbol activity of one Nasdaq TotalView-ITCH 5.0 day (stdin, uncompressed, 2-byte length-prefixed messages),
 * for the stock selection of prereg amendment A9a (configs/v2_prereg.yaml).
 *   zcat S112825-v50.txt.gz | tools/itch_symstats > symstats_2025-11-28.tsv
 * Output (tab-separated, one row per stock-directory entry):
 *   symbol locate market_category financial_status issue_class issue_subtype authenticity etp_flag
 *   n_add n_exec exec_shares n_hidden last_px
 * n_add = A + F messages; n_exec = visible executions (E + C messages); exec_shares = their shares;
 * n_hidden = P messages; last_px = price of the last C or P message (USD, 0 if none).
 * Layouts: Nasdaq TotalView-ITCH 5.0 specification (Stock Directory 'R': symbol 11/8, market category 19,
 * financial status 20, issue classification 26, issue sub-type 27/2, authenticity 29, ETP flag 33). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint16_t be16(const uint8_t *p) { return (uint16_t)(p[0] << 8 | p[1]); }
static inline uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }

typedef struct {
    char sym[9], mcat, fin, cls, sub[3], auth, etp;
    int seen;
    uint64_t n_add, n_exec, exec_sh, n_hid;
    uint32_t last_px;
} st_t;

int main(void) {
    st_t *S = calloc(65536, sizeof(st_t));
    static uint8_t buf[1 << 16];
    static char ibuf[1 << 22];
    setvbuf(stdin, ibuf, _IOFBF, sizeof ibuf);
    uint8_t lenb[2];
    uint64_t n_all = 0;
    while (fread(lenb, 1, 2, stdin) == 2) {
        unsigned len = be16(lenb);
        if (len == 0 || fread(buf, 1, len, stdin) != len) break;
        n_all++;
        uint8_t t = buf[0];
        st_t *s = &S[be16(buf + 1)];
        switch (t) {
        case 'R':
            memcpy(s->sym, buf + 11, 8); s->sym[8] = 0;
            for (int i = 7; i >= 0 && s->sym[i] == ' '; i--) s->sym[i] = 0;
            s->mcat = (char)buf[19]; s->fin = (char)buf[20]; s->cls = (char)buf[26];
            s->sub[0] = (char)buf[27]; s->sub[1] = (char)buf[28]; s->sub[2] = 0;
            for (int i = 1; i >= 0 && s->sub[i] == ' '; i--) s->sub[i] = 0;
            s->auth = (char)buf[29]; s->etp = (char)buf[33]; s->seen = 1;
            break;
        case 'A': case 'F': s->n_add++; break;
        case 'E': s->n_exec++; s->exec_sh += be32(buf + 19); break;
        case 'C': s->n_exec++; s->exec_sh += be32(buf + 19); s->last_px = be32(buf + 32); break;
        case 'P': s->n_hid++; s->last_px = be32(buf + 32); break;
        default: break;
        }
    }
    printf("symbol\tlocate\tmarket_category\tfinancial_status\tissue_class\tissue_subtype\tauthenticity\tetp_flag\t"
           "n_add\tn_exec\texec_shares\tn_hidden\tlast_px\n");
    for (int l = 0; l < 65536; l++) {
        st_t *s = &S[l];
        if (!s->seen) continue;
        printf("%s\t%d\t%c\t%c\t%c\t%s\t%c\t%c\t%llu\t%llu\t%llu\t%llu\t%.4f\n", s->sym, l, s->mcat, s->fin, s->cls,
               s->sub, s->auth, s->etp, (unsigned long long)s->n_add, (unsigned long long)s->n_exec,
               (unsigned long long)s->exec_sh, (unsigned long long)s->n_hid, s->last_px / 1e4);
    }
    fprintf(stderr, "MESSAGES %llu\n", (unsigned long long)n_all);
    return 0;
}
