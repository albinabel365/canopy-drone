import json,sys,numpy as np
n=sys.argv[1]
d=json.load(open(f'results_{n}.json'))
print('==',n)
runs=d['runs']
print('overall per seed',[round(r['summary']['all']['success'],3) for r in runs])
print('L10 per seed',[round(r['summary']['10']['success'],3) for r in runs])
P=d['pooled']
print('per-level',[round(P[str(l)]['success'],3) for l in range(1,11)])
print('coll',[round(P[str(l)]['collisions'],2) for l in range(1,11)], P['all']['collisions'])
print('att',[round(P[str(l)]['attempts'],2) for l in range(1,11)])
print('first',[round(P[str(l)]['first_attempt_success'],3) for l in range(1,11)])
print('clean',[round(P[str(l)]['clean'],3) for l in range(1,11)])
print('eff',[round(P[str(l)]['efficiency'],3) for l in range(1,11)])
print('L8-10',np.mean([P[str(l)]['success'] for l in (8,9,10)]))
print('train',[round(r['train_sec']) for r in runs],'eval',[round(r['eval_sec']) for r in runs])
# learning curve of training flights
for r in runs[:1]:
    c=r['curve']; 
    for lo,hi in [(0,50000),(50000,100000),(100000,200000),(200000,300001)]:
        s=[x for x in c if lo<=x['step']<hi]
        print('train',lo,hi,len(s),round(np.mean([x['success'] for x in s]),3),round(np.mean([x['collisions'] for x in s]),2))
for s in range(3):
    try:
        L=json.load(open(f'log_{n}_s{s}.json'))
    except Exception: continue
    print('seed',s,'AUC',[round(c['bump_auc'],3) for c in L['checkpoints']],'R2',[round(c['prog_r2'],3) for c in L['checkpoints']])
    print(' visited tr/ev',L['visited_train'],L['visited_eval'],'reanch',round(L['reanchor_frac'],3),'lam',round(L['lam_c'],2))
    print(' coll rate by phase',[round(b/max(1,t),4) for b,t in zip(L['bumps_by_phase'],L['steps_by_phase'])],'eval',round(L['eval_bumps']/L['eval_steps'],4))
    if s==0: print(' D',L['D'])
