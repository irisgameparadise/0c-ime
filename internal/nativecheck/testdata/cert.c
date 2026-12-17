// 認證式決策的隨機對拍：在區間內取點，認證成功時，zc_decide 與提示條件的結果必須與認證相同。
#include "../../../core/native/cert.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double rnd(void) { return (double)rand()/RAND_MAX; }

int main(void) {
    srand(7);
    long certified=0, total=0, hints=0;
    for (int iter=0; iter<400000; ++iter) {
        size_t count=2+rand()%5;
        zc_seq_candidate rows[ZC_SEQ_CANDIDATES]={0};
        double lo[ZC_SEQ_CANDIDATES], hi[ZC_SEQ_CANDIDATES];
        bool blo[ZC_SEQ_CANDIDATES]={0}, bhi[ZC_SEQ_CANDIDATES]={0}, sup[ZC_SEQ_CANDIDATES];
        double tick=(rand()%3==0) ? 0.5 : 0.001; // 製造並列
        for (size_t i=0; i<count; ++i) {
            rows[i].path.score=floor(rnd()*6/tick)*tick;
            double c=-floor(rnd()*30)*tick, w=(rand()%4==0) ? 0 : rnd()*(rand()%2 ? 0.3 : 3);
            lo[i]=c-w; hi[i]=c+w;
            sup[i]=rand()%4!=0;
            if (i) { blo[i]=rand()%8==0; bhi[i]=blo[i] || rand()%3==0; }
        }
        double weight=(rand()%5==0) ? 1e-40 : 0.2+rnd()*2;
        double margin=rand()%3 ? rnd()*2 : 0, gap=rand()%4 ? rnd()*3 : 0;
        bool last=rand()%4!=0;
        zc_cert_state st[ZC_SEQ_CANDIDATES];
        zc_cert_states(count,lo,hi,weight,blo,bhi,st);
        zc_cert_result res;
        ++total;
        if (!zc_cert_decide(rows,count,lo,hi,weight,margin,gap,last,st,sup,false,&res)) continue;
        ++certified;
        hints+=res.hint;
        for (int t=0; t<40; ++t) {
            double s[ZC_SEQ_CANDIDATES];
            bool bl[ZC_SEQ_CANDIDATES]={0};
            for (size_t i=0; i<count; ++i) {
                int pick=rand()%4;
                s[i]=pick==0 ? lo[i] : pick==1 ? hi[i] : lo[i]+rnd()*(hi[i]-lo[i]);
            }
            for (size_t i=1; i<count; ++i) {
                bool p=weight*(s[i]-s[0])<=10;
                bl[i]= blo[i] || (bhi[i] && p);
            }
            zc_decision d=zc_decide(rows,count,s,weight,margin,bl);
            assert(d.winner==res.winner);
            bool hint=last && gap>0 && d.second!=SIZE_MAX && d.gap<gap && sup[d.second];
            assert(hint==res.hint);
            if (hint) assert(d.second==res.second);
        }
    }
    printf("cert: %ld/%ld certified, %ld with hint\n",certified,total,hints);
    // 只認首選：winner 仍須與精確分數相同（提示欄不保證）。
    long first=0;
    srand(11);
    for (int iter=0; iter<100000; ++iter) {
        size_t count=2+rand()%4;
        zc_seq_candidate rows[ZC_SEQ_CANDIDATES]={0};
        double lo[ZC_SEQ_CANDIDATES], hi[ZC_SEQ_CANDIDATES];
        bool bl0[ZC_SEQ_CANDIDATES]={0}, sup[ZC_SEQ_CANDIDATES];
        for (size_t i=0; i<count; ++i) {
            rows[i].path.score=rnd()*4;
            double c=-rnd()*5, w=rnd()*0.4;
            lo[i]=c-w; hi[i]=c+w; sup[i]=true;
        }
        zc_cert_state st[ZC_SEQ_CANDIDATES];
        zc_cert_states(count,lo,hi,1,bl0,bl0,st);
        zc_cert_result res;
        if (!zc_cert_decide(rows,count,lo,hi,1,0.3,1,true,st,sup,true,&res)) continue;
        ++first;
        for (int t=0; t<20; ++t) {
            double s[ZC_SEQ_CANDIDATES];
            for (size_t i=0; i<count; ++i) s[i]=lo[i]+rnd()*(hi[i]-lo[i]);
            assert(zc_decide(rows,count,s,1,0.3,NULL).winner==res.winner);
        }
    }
    printf("cert first-only: %ld certified\n",first);
    assert(certified>total/20);
    return 0;
}
