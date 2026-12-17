// 認證端點外推的收縮測試：精確端的 fused=score+weight*s 可能被編成 FMA，也可能不是。
// 門檻取在兩種算法的邊界上，認證成功時決策必須與（以任一種方式編譯的）zc_decide 相同。
#include "../../../core/native/cert.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double rnd(void) { return (double)rand()/RAND_MAX; }

int main(void) {
    srand(5);
    long certified=0, total=0, boundary_ok=0;
    for (long iter=0; iter<3000000; ++iter) {
        zc_seq_candidate rows[2]={0};
        rows[0].path.score=-rnd()*20;
        rows[1].path.score=-rnd()*20;
        double weight=0.05+rnd()*3;
        double s[2]={-rnd()*30,-rnd()*30};
        volatile double p0=weight*s[0], p1=weight*s[1];
        double plain=(rows[1].path.score+p1)-(rows[0].path.score+p0);
        double fused=fma(weight,s[1],rows[1].path.score)-fma(weight,s[0],rows[0].path.score);
        double cands[]={plain,fused,nextafter(plain,0),nextafter(fused,0),nextafter(plain,1e9),nextafter(fused,1e9)};
        for (int m=0; m<6; ++m) {
            double margin=cands[m];
            if (!(margin>=0)) continue;
            bool z[2]={0};
            zc_cert_state st[2];
            double lo[2]={s[0],s[1]}, hi[2]={s[0],s[1]};
            zc_cert_states(2,lo,hi,weight,z,z,st);
            bool sup[2]={true,true};
            zc_cert_result res;
            ++total;
            if (!zc_cert_decide(rows,2,lo,hi,weight,margin,0,false,st,sup,false,&res)) continue;
            ++certified;
            zc_decision d=zc_decide(rows,2,s,weight,margin,NULL);
            assert(d.winner==res.winner);
            boundary_ok+=fabs(plain-fused)>0;
        }
    }
    printf("cert fma: %ld/%ld certified, %ld at plain!=fma\n",certified,total,boundary_ok);
    return 0;
}
