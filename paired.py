import csv,statistics as st
rows=[r for s in (7,17,37) for f in ('items','extra','gate') for r in csv.DictReader(open(f'{f}{s}.csv'))]
arms=list(dict.fromkeys(r['arm'] for r in rows))
tasks=list(dict.fromkeys(r['task'] for r in rows))
def subset(arm):return [r for r in rows if r['arm']==arm]
ref=subset('history')
with open('paired.csv','w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['arm','macro composition','macro computed copy','N','changed answer tokens vs history','history wins','history losses'])
 for a in arms:
  x=subset(a)
  assert len(x)==len(ref) and all(all(i[k]==j[k] for k in ('seed','task','item','intermediate')) for i,j in zip(x,ref))
  s=[st.mean(st.mean(int(r[k]) for r in x if r['task']==t) for t in tasks) for k in ('compose','copy')]
  result=[a,*[round(v,5) for v in s],len(x),sum(i['answer_token']!=j['answer_token'] for i,j in zip(x,ref)),sum(i['compose']<j['compose'] for i,j in zip(x,ref)),sum(i['compose']>j['compose'] for i,j in zip(x,ref))]
  print(*result);w.writerow(result)

