import csv,json,statistics,pathlib,math
R=pathlib.Path(__file__).resolve().parent
V=R.parent/'cataframe-videosum-20261213-r1'
def quantile(x,q):
 s=sorted(x);p=(len(s)-1)*q;i=int(p);return s[i]+(s[min(i+1,len(s)-1)]-s[i])*(p-i)
rows=[]
for p in sorted((V/'results').glob('*__test__*/attempt_01/prediction.json')):
 r=json.loads(p.read_text());a=json.loads((p.parent/'interface_audit.json').read_text());t=a['original_frame_timestamps_sec'];gaps=[b-a for a,b in zip(t,t[1:])];spans=[t[i+1]-t[i] for i in range(0,len(t),2)]
 rows.append(dict(method=r['method'],video_id=r['video_id'],actual_k=len(t),max_gap_sec=max(gaps),median_gap_sec=statistics.median(gaps),pair_span_mean_sec=statistics.mean(spans),pair_span_p95_sec=quantile(spans,.95)))
assert len(rows)==364
with (R/'selection_time_coverage.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=[]
for m in sorted({r['method'] for r in rows}):
 z=[r for r in rows if r['method']==m];summary.append(dict(method=m,n=len(z),mean_max_gap_sec=statistics.mean(r['max_gap_sec'] for r in z),median_video_max_gap_sec=statistics.median(r['max_gap_sec'] for r in z),mean_pair_span_sec=statistics.mean(r['pair_span_mean_sec'] for r in z),mean_pair_span_p95_sec=statistics.mean(r['pair_span_p95_sec'] for r in z)))
(R/'selection_time_coverage_summary.json').write_text(json.dumps(dict(note='Descriptive actual selected-time coverage and Qwen temporal-pair span diagnostics. No GT, no semantic labels, no causal attribution; no parameter changes.',rows=summary),indent=2))
for s in summary:print(s)
