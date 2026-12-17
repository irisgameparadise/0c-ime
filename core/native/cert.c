#include "cert.h"
#include <math.h>

// 分數端點轉融合值時，乘與加在不同編譯單元可能被收縮成 FMA。乘積先各往外一步，
// 加總後再往外兩步，涵蓋有無收縮的差異（兩者相差至多一次乘積捨入）。
static double up1(double x) { return nextafter(x,INFINITY); }
static double dn1(double x) { return nextafter(x,-INFINITY); }
static double up2(double x) { return up1(up1(x)); }
static double dn2(double x) { return dn1(dn1(x)); }

void zc_cert_states(size_t count, const double *lo, const double *hi, double weight,
                    const bool *blocked_lo, const bool *blocked_hi, zc_cert_state *state) {
    state[0]=ZC_CERT_ALIVE;
    for (size_t i=1; i<count; ++i) {
        if (blocked_lo[i]) { state[i]=ZC_CERT_DEAD; continue; }
        if (!blocked_hi[i]) { state[i]=ZC_CERT_ALIVE; continue; }
        // P＝weight*(s_i-s_0)<=10。上界與下界都往外推。
        double top=up1(weight*up1(hi[i]-lo[0]));
        double bottom=dn1(weight*dn1(lo[i]-hi[0]));
        state[i]=top<=10 ? ZC_CERT_DEAD : bottom>10 ? ZC_CERT_ALIVE : ZC_CERT_UNKNOWN;
    }
}

bool zc_cert_decide(const zc_seq_candidate *rows, size_t count, const double *lo, const double *hi,
                    double weight, double margin, double hint_gap, bool last,
                    const zc_cert_state *state, const bool *supported, bool winner_only, zc_cert_result *out) {
    if (!rows || !count || count>ZC_SEQ_CANDIDATES || !lo || !hi || !state || !out ||
        !isfinite(weight) || weight<=0 || !isfinite(margin) || margin<0) return false;
    double f_lo[ZC_SEQ_CANDIDATES], f_hi[ZC_SEQ_CANDIDATES];
    for (size_t i=0; i<count; ++i) {
        if (state[i]==ZC_CERT_DEAD) continue;
        if (!isfinite(lo[i]) || !isfinite(hi[i]) || lo[i]>hi[i]) return false;
        double base=rows[i].path.score;
        f_lo[i]=dn2(base+dn1(weight*lo[i]));
        f_hi[i]=up2(base+up1(weight*hi[i]));
        if (!isfinite(f_lo[i]) || !isfinite(f_hi[i])) return false;
    }
    #define POSSIBLE(j) (state[j]!=ZC_CERT_DEAD)
    size_t w=SIZE_MAX;
    bool zero=true;
    for (size_t j=1; j<count && zero; ++j)
        if (POSSIBLE(j) && !(up2(f_hi[j]-f_lo[0])<=margin)) zero=false;
    if (zero) w=0;
    for (size_t k=1; k<count && w==SIZE_MAX; ++k) {
        if (state[k]!=ZC_CERT_ALIVE || !(dn2(f_lo[k]-f_hi[0])>margin)) continue;
        bool best=true;
        for (size_t j=0; j<count && best; ++j)
            if (j!=k && POSSIBLE(j) && !(f_lo[k]>f_hi[j])) best=false;
        if (best) w=k;
    }
    if (w==SIZE_MAX) return false;
    out->winner=w;
    out->hint=false;
    out->second=SIZE_MAX;
    out->hint_exact=true;
    if (!last || !(hint_gap>0)) return true;
    // 沒有其他可能活著的候選：沒有 second。
    double top=-INFINITY;
    bool any=false;
    for (size_t j=0; j<count; ++j)
        if (j!=w && POSSIBLE(j)) { any=true; if (f_hi[j]>top) top=f_hi[j]; }
    if (!any) return true;
    if (dn2(f_lo[w]-top)>=hint_gap) return true;
    // 找出確定的 second。嚴格不等號與 >= 等價：端點已往外推兩步，端點相等時真值必嚴格大於。
    for (size_t m=0; m<count; ++m) {
        if (m==w || state[m]!=ZC_CERT_ALIVE) continue;
        bool best=true;
        for (size_t j=0; j<count && best; ++j)
            if (j!=w && j!=m && POSSIBLE(j) && !(f_lo[m]>f_hi[j])) best=false;
        if (!best) continue;
        if (!supported[m]) return true; // 提示條件的最後一項不成立，確定沒有提示
        if (up2(f_hi[w]-f_lo[m])<hint_gap) {
            out->hint=true;
            out->second=m;
            return true;
        }
        if (dn2(f_lo[w]-f_hi[m])>=hint_gap) return true;
        break;
    }
    if (winner_only) { out->hint_exact=false; return true; }
    return false;
}
