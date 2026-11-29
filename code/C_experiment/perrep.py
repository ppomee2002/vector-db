import sys; sys.path.insert(0, ".")
import analyze_c3c as A
runs=[r for r in A.load("res/main_1129_1050") if r["rc"]==0 and r["n_err"]==0]
G=[1,2,3,4,6,8,12,16]
for c,k in (("D",4),("R",2)):
  print(f"== {c} k={k}")
  for rep in (1,2,3):
    rs={r["n"]:r for r in runs if r["cond"]==c and r["rep"]==rep}
    mx=max(rs[n]["qps"] for n in G); ratio=rs[k]["qps"]/mx
    hi=[n for n in G if rs[n]["qps"]>=0.9*mx]; pmin=min(rs[n]["p95"] for n in hi)
    print(f" r{rep}: QPS {rs[k]['qps']:.1f} / 최고 {mx:.1f} (k={max(G,key=lambda n:rs[n]['qps'])}) = {ratio:.3f} {'OK' if ratio>=0.9 else 'X'} | p95 {rs[k]['p95']:.1f} / 회차최소 {pmin:.1f} = {rs[k]['p95']/pmin:.2f}")
  # 각 회차 단독으로 좋음 집합
  for rep in (1,2,3):
    rs={r["n"]:r for r in runs if r["cond"]==c and r["rep"]==rep}
    mx=max(rs[n]["qps"] for n in G); hi=[n for n in G if rs[n]["qps"]>=0.9*mx]; pmin=min(rs[n]["p95"] for n in hi)
    print(f"  r{rep} 좋음 {[n for n in hi if rs[n]['p95']<=1.2*pmin]}  QPS {[round(rs[n]['qps']) for n in G]}")
print("== 회차별 실행 시각순")
for r in sorted(runs,key=lambda r:r["t0"]):
  print(f"r{r['rep']} {r['cond']} c{r['n']:>2} QPS {r['qps']:6.1f} p95 {r['p95']:6.1f} search_p50 {r['search_p50']:.2f} fetch_mean {r['fetch_mean']:.2f} KB {r['b']/1024:.1f}")
