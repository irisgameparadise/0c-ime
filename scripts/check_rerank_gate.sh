#!/bin/sh
# rerank.c 的認證路徑守門：精確分數陣列 scores 只能出現在下列整行（去掉前後空白後完全相同）；
# 融合差 gap 只能出現在提示條件與認證路徑的設定。測試鉤子區塊（QSEL_TEST_HOOKS）不計。
set -eu
f="${1:-core/native/rerank.c}"
body=$(awk '/^#ifdef QSEL_TEST_HOOKS/{skip=1;next} skip&&/^#(else|endif)/{skip=0;next} !skip{print}' "$f" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
allow_scores='double scores[ZC_SEQ_CANDIDATES];
memcpy(out,c->scores,q->count*sizeof(double));
memcpy(c->scores,out,q->count*sizeof(double));
const double *scores, double weight, bool *blocked) {
(habit ? weight*(scores[i]-scores[0])<=10 : picked && !chose);
double scores[ZC_SEQ_CANDIDATES];
if (!score(r,&opt->model,&q,scores)) goto done;
veto(d,input,n,rows,kept,scores,weight,blocked);
decision=zc_decide(candidates,kept,scores,weight,margin,blocked);'
allow_gap='decision->gap=est.gap;
if (last && opt->hint_gap>0 && decision.second!=SIZE_MAX && decision.gap<opt->hint_gap && supported(rows+decision.second,false)) {'
bad=$(printf '%s\n' "$body" | grep -w 'scores' | grep -vxF "$allow_scores" || true)
gap=$(printf '%s\n' "$body" | grep -E '\.gap|->gap' | grep -vxF "$allow_gap" || true)
if [ -n "$bad$gap" ]; then echo "rerank gate: unexpected use"; printf '%s\n%s\n' "$bad" "$gap"; exit 1; fi
n=$(printf '%s\n' "$body" | grep -cxF '(habit ? weight*(scores[i]-scores[0])<=10 : picked && !chose);')
[ "$n" = 1 ] || { echo "rerank gate: veto must read scores exactly once (found $n)"; exit 1; }
echo "rerank gate ok"
