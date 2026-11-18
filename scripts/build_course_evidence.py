"""Build course evidence from local records only; never trains or connects remotely."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from src.algorithms import load_model
from src.environments import make_env
from src.evaluate import evaluate_policy
ROOT=Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();out=a.output_dir;out.mkdir(parents=True,exist_ok=False)
 ref=ROOT/'results/analysis/paired_extension_20261101/comparison_cumulative10'
 table=pd.read_csv(ROOT/'results/analysis/course_delivery_20261104_lstm/per_seed_metrics.csv')
 table.to_csv(out/'per_seed_metrics.csv',index=False)
 table.groupby(['experiment','split']).agg({c:['mean','std','count'] for c in ['success_rate','mean_return','median_successful_steps','normalized_training_auc','steps_to_80_percent','wall_clock_seconds']}).to_csv(out/'all_metrics.csv')
 inventory=[];replays=[]
 for g in ['baseline','improved','lstm']:
  for s in range(10):
   run=ROOT/f'results/{g}/seed_{s}';model=ROOT/f'checkpoints/{g}/seed_{s}/final.zip'
   r={'experiment':g,'training_seed':s,'raw_records_present':(run/'status.json').exists(),'checkpoint_present':model.exists()}
   if model.exists():
    r['sha256']=sha(model);summary=json.loads((run/'test/final/summary.json').read_text())
    if r['sha256'] != summary['model_sha256']:
     raise ValueError(f'Checkpoint hash differs: {model}')
    import yaml
    cfg=yaml.safe_load((run/'config.yaml').read_text())
    m=load_model(model,cfg,device='cpu');r['load_verified']=True
    if (g in ['baseline','improved'] and s==0) or (g=='lstm' and s in [0,1]):
     for size in [6,8]:
      import yaml
      cfg=yaml.safe_load((run/'config.yaml').read_text())
      env=make_env(f'MiniGrid-DoorKey-{size}x{size}-v0',frame_stack=cfg['frame_stack'])
      rows=evaluate_policy(m,env,[20000,20001]);env.close()
      old=pd.read_csv(run/f'test/final/MiniGrid-DoorKey-{size}x{size}-v0_episodes.csv').iloc[:2]
      if old.episode_seed.tolist() != [20000,20001] or [row['episode_seed'] for row in rows] != [20000,20001]:
       raise ValueError(f'Replay seed or count differs: {run}, {size}x{size}')
      for row,record in zip(rows,old.to_dict('records')):
       if (row['success'] != record['success'] or row['steps'] != record['steps']
           or not np.isclose(row['return'], record['return'], atol=1e-6, rtol=0)):
        raise ValueError(f"Replay differs: {run}, {size}x{size}, seed {row['episode_seed']}")
      replays.append({'experiment':g,'seed':s,'size':size,'episodes':rows,'matches_recorded':True})
   inventory.append(r)
 (out/'inventory.json').write_text(json.dumps(inventory,indent=2));(out/'replay_checks.json').write_text(json.dumps(replays,indent=2))
 colors={'baseline':'#2b6485','improved':'#bc6337','lstm':'#637754'};labels={'baseline':'K=1 PPO','improved':'K=4 PPO','lstm':'CNN + LSTM'}
 curves=pd.read_csv(ref/'learning_curves.csv')
 for s in range(10):
  c=pd.read_csv(ROOT/f'results/lstm/seed_{s}/validation.csv');c['experiment']='lstm';c['training_seed']=s;curves=pd.concat([curves,c],ignore_index=True)
 curves.to_csv(out/'learning_curves.csv',index=False)
 def save(name):
  plt.savefig(out/f'{name}.png',dpi=180,bbox_inches='tight');plt.savefig(out/f'{name}.pdf',bbox_inches='tight');plt.close()
 fig,axes=plt.subplots(1,3,figsize=(12,3.1),sharey=True,layout='constrained')
 for ax,g in zip(axes,colors):
  c=curves[curves.experiment==g]
  for _,v in c.groupby('training_seed'): ax.plot(v.environment_steps/1e6,v.success_rate,color=colors[g],alpha=.25,lw=1)
  st=c.groupby('environment_steps').success_rate.agg(['mean','std']);x=st.index.to_numpy()/1e6
  ax.plot(x,st['mean'],color=colors[g],lw=2.5);ax.fill_between(x,np.clip(st['mean']-st['std'],0,1),np.clip(st['mean']+st['std'],0,1),color=colors[g],alpha=.10)
  ax.set(title=labels[g]+' (n=10)',xlabel='Training steps (millions)',ylim=(-.02,1.02));ax.spines[['top','right']].set_visible(False)
 axes[0].set_ylabel('6x6 validation success');save('learning')
 fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
 for ax,split in zip(axes,['6x6','8x8']):
  for x,g in enumerate(colors):
   vals=table[(table.experiment==g)&(table.split==split)].success_rate.to_numpy();ax.scatter(x+np.linspace(-.11,.11,len(vals)),vals,color=colors[g],s=23);ax.errorbar(x,vals.mean(),yerr=vals.std(ddof=1),fmt='_',color='black',capsize=6,ms=22)
  ax.set(xticks=[0,1,2],xticklabels=list(labels.values()),ylim=(-.05,1.25),title=split+' final test',ylabel='Success rate');ax.spines[['top','right']].set_visible(False)
 save('success')
 cases=[]
 for g in ['baseline','improved']:
  pool=[]
  for s in range(3):
   rows=json.loads((ROOT/f'results/{g}/seed_{s}/test/final/MiniGrid-DoorKey-8x8-v0_trajectories.json').read_text())
   if isinstance(rows,dict): rows=rows.get('episodes',rows.get('trajectories',[]))
   for r in rows:r['training_seed']=s;r['experiment']=g
   pool+=rows
  # One success and one failure per method, with reproducible identity ordering.
  for success in [True,False]:cases.append(next(r for r in sorted(pool,key=lambda x:(x['training_seed'],x['episode_seed'])) if r['success']==success))
 fig,axes=plt.subplots(1,4,figsize=(12,3.4),layout='constrained')
 for i,(ax,r) in enumerate(zip(axes,cases)):
  grid=np.array(r['initial_grid']);size=grid.shape[0]
  for x in range(size):
   for y in range(size):
    k=int(grid[x,y,0]);ax.add_patch(Rectangle((x-.5,y-.5),1,1,fc={2:'#61717a',4:'#e6bc72',5:'#fff1b8',8:'#98d6a4'}.get(k,'#fafaf6'),ec='#ddd',lw=.4))
    if k in [4,5,8]:ax.text(x,y,{4:'D',5:'K',8:'G'}[k],ha='center',va='center',fontsize=9)
  xy=np.array([v['position'] for v in r['trajectory']]+[r['trajectory'][-1]['state_after']['position']]);ax.plot(xy[:,0],xy[:,1],color=colors[r['experiment']],lw=1.7);ax.scatter(*xy[0],s=35,color='black',marker='o');ax.scatter(*xy[-1],s=45,color='red',marker='x')
  ax.set(xlim=(-.5,size-.5),ylim=(size-.5,-.5),aspect='equal',xticks=[],yticks=[],title=f"{chr(65+i)}  {labels[r['experiment']]}\n{'Success' if r['success'] else 'Failure'}, {r['steps']} steps\ntrain {r['training_seed']}, map {r['episode_seed']}")
 save('cases')
 (out/'cases.json').write_text(json.dumps(cases,indent=2))
 sources=[ref/'per_seed_metrics.csv',ref/'learning_curves.csv',ref/'paired_bootstrap_intervals.csv',ROOT/'results/analysis/course_delivery_20261104_lstm/per_seed_metrics.csv']
 (out/'provenance.json').write_text(json.dumps({'inputs':{str(p.relative_to(ROOT)):sha(p) for p in sources},'reference_scope':'Historical K=1/K=4 ten-seed summaries imported; raw seeds 3-9 unavailable locally','local_models_checked':sum(r['checkpoint_present'] for r in inventory),'replay_episodes':sum(len(check['episodes']) for check in replays),'case_selection':'First success and first failure by training seed and episode seed, each method, 8x8','case_source_scope':'Local original seeds 0-2; illustrative, not random sample'},indent=2))
 print(out)
if __name__=='__main__':main()
