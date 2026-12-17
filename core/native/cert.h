#ifndef ZC_CERT_H
#define ZC_CERT_H

#include "neural.h"

// 區間分數的認證式決策。給定每個候選分數的區間 [lo,hi]（包住精確分數），
// 判斷 zc_decide 加上提示條件的結果是否與區間內任何精確分數下相同。
// 判不出時回傳 false，呼叫端改用精確分數與 zc_decide。
typedef enum { ZC_CERT_DEAD, ZC_CERT_ALIVE, ZC_CERT_UNKNOWN } zc_cert_state;

typedef struct {
    size_t winner;
    bool hint;      // 是否留下提示
    size_t second;  // hint 為真時的提示列
    bool hint_exact; // 假表示只認首選：提示欄沒有被認證，由呼叫端估計
} zc_cert_result;

// blocked_lo：分數對否決恆不成立時的結果；blocked_hi：恆成立時的結果。
// 兩者之間的差異由 weight*(s[i]-s[0])<=10 決定，此處用區間解析。
void zc_cert_states(size_t count, const double *lo, const double *hi, double weight,
                    const bool *blocked_lo, const bool *blocked_hi, zc_cert_state *state);
bool zc_cert_decide(const zc_seq_candidate *rows, size_t count, const double *lo, const double *hi,
                    double weight, double margin, double hint_gap, bool last,
                    const zc_cert_state *state, const bool *supported, bool winner_only, zc_cert_result *out);
#endif
