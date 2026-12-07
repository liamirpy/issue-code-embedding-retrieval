"""Complete saved-result analysis for LoRA; never load a pretrained model."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load
from .dataset import FrozenQueryDataset,sha256
from .full_alignment import stability
from .full_lora import validation_difference
from .finalize_lora_report import verify_checkpoint
from .diagnose_full_alignment import aggregate


def read(path):return json.loads(Path(path).read_text())
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def verify_gradient_record(record):
    groups=record['gradient_groups']
    values=[groups[k] for k in ('lora_A','lora_B','projection')]
    if not all(math.isfinite(x) and x>=0 for x in values):raise ValueError('Invalid gradient norms')
    expected=math.sqrt(sum(x*x for x in values))
    if not math.isclose(expected,record['gradient_norm_before_clip'],rel_tol=2e-5,abs_tol=1e-7):raise ValueError('Global gradient norm inconsistent with disjoint groups')
    if record['optimizer_learning_rates']!=[.0002,.001]:raise ValueError('Learning rates differ from protocol')
    return expected


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run-dir','original-run','infonce-history','train-bundle','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args(argv);run=a.run_dir;out=a.output_dir
    if out.exists():raise ValueError('Fresh analysis output required')
    inputs=(run,a.original_run,a.infonce_history,a.train_bundle)
    if any(out.resolve().is_relative_to(x.resolve()) for x in inputs):raise ValueError('Output overlaps immutable input')
    hashes={str(f.resolve()):sha256(f.read_bytes()) for base in inputs for f in base.rglob('*') if f.is_file()}
    d=FrozenQueryDataset(a.train_bundle);ids=[s.sample_id for s in d.samples]
    completion=read(run/'report_repair_v1/summary.json');assert completion['status']=='complete' and completion['global_steps']==1460
    raw=read(run/'run.json');assert raw['status']=='failed' and raw['error_type']=='ModuleNotFoundError'
    assert raw['provenance']['protocol']['loss']=='unchanged RepositoryInfoNCELoss'
    assert raw['provenance']['protocol']['cached_training_features'] is False
    manifest_hash=sha256((a.train_bundle/'manifest.json').read_bytes())
    assert manifest_hash==raw['provenance']['training_bundle_manifest_sha256']
    for e in range(11):verify_checkpoint(run/f'epoch_{e:04d}',e)
    initial=load((run/'epoch_0000/trainable.safetensors').read_bytes())
    old_head=load((a.original_run/'epoch_0000/projection.safetensors').read_bytes())
    assert all(torch.equal(initial[n],old_head[n]) for n in old_head)
    final=load((run/'epoch_0010/trainable.safetensors').read_bytes());updates={}
    for group,match in [('lora_A',lambda n:'.lora_A.' in n),('lora_B',lambda n:'.lora_B.' in n),('projection',lambda n:n.startswith('projection.'))]:
        keys=[n for n in initial if match(n)]
        updates[group]={'tensor_count':len(keys),'changed_tensors':sum(not torch.equal(initial[n],final[n]) for n in keys),
            'delta_l2':math.sqrt(sum(float((final[n].double()-initial[n].double()).square().sum()) for n in keys))}
    steps=[json.loads(x) for x in (run/'steps.jsonl').read_text().splitlines()]
    original_steps=[json.loads(x) for x in (a.original_run/'steps.jsonl').read_text().splitlines()]
    assert len(steps)==len(original_steps)==1460
    for x,y in zip(steps,original_steps):
        assert x['sample_ids']==y['sample_ids'];verify_gradient_record(x)
    sanity=read(run/'sanity.json');assert sanity['status']=='passed' and sanity['exact_initial_state_restored_before_full_training']
    original_epochs=[json.loads(x) for x in (a.original_run/'epochs.jsonl').read_text().splitlines()]
    lora_epochs=[json.loads(x) for x in (run/'epochs.jsonl').read_text().splitlines()]
    records={};breakdowns={};curves=[];validation_rows=[];validation={};group_gradients=[]
    for method in ('infonce','lora'):
        previous=None
        for e in range(11):
            training=read(a.infonce_history/f'infonce_training_epoch_{e:04d}.json') if method=='infonce' else read(run/f'training_epoch_{e:04d}.json')
            rows=training['per_query'];assert [r['sample_id'] for r in rows]==ids
            for r,s in zip(rows,d.samples):assert r['inventory_entry_id']==d.targets[s.target_index].inventory_entry_id
            name=f'{method}_{e}';records[name]=rows;breakdowns[name]={'overall':aggregate(rows)}
            for field,group in (('query_type','by_query_type'),('repository','by_repository')):
                breakdowns[name][group]={value:aggregate([r for r in rows if r[field]==value]) for value in sorted({r[field] for r in rows})}
            val=original_epochs[e]['validation'] if method=='infonce' else read(run/f'validation_epoch_{e:04d}.json');validation[name]=val
            assert val['task_count']==16 and val['mapped_task_count']==15
            assert abs(sum(r['reciprocal_rank'] for r in val['per_task'])/16-val['mrr_all'])<1e-12
            curves.append({'method':method,'epoch':e,'online_loss':(original_epochs if method=='infonce' else lora_epochs)[e]['train_loss'],'synthetic':breakdowns[name]['overall'],'validation_mrr_all':val['mrr_all'],
                'validation_mrr_covered':val['mrr_covered'],'validation_hit_at_k':val['hit_at_k'],'stability':stability(previous,rows)})
            previous=rows
            for r in val['per_task']:validation_rows.append({'method':method,'epoch':e,'instance_id':r['instance_id'],'repository':r['repository'],
                'first_positive_rank':r['first_positive_rank'],'rr':r['reciprocal_rank'],**{f'hit_at_{k}':r['hit_at_k'][str(k)] for k in (1,5,10)}})
            if method=='lora' and e:
                selected=[r for r in steps if r['epoch']==e];sizes=[len(r['sample_ids']) for r in selected];n=sum(sizes)
                group_gradients.append({'epoch':e,'online_loss':sum(r['loss']*c for r,c in zip(selected,sizes))/n,
                    'clipped_updates':sum(r['gradient_norm_before_clip']>1 for r in selected),
                    'gradient_norm_means':{g:sum(r['gradient_groups'][g]*c for r,c in zip(selected,sizes))/n for g in ('lora_A','lora_B','projection')}})
    best=max(range(11),key=lambda e:(validation[f'lora_{e}']['mrr_all'],-e));assert best==completion['best_epoch']==2
    assert [r['target_rank'] for r in records['infonce_0']]==[r['target_rank'] for r in records['lora_0']]
    nearest=read(run/'code_nearest_cosines.json');neighbor_groups={}
    for name in ('infonce_4','lora_2','infonce_10','lora_10'):
        rows=records[name];neighbor_groups[name]={}
        for t in (.99,.999,.9999):
            for close in (True,False):
                group=[r for r in rows if (nearest[r['inventory_entry_id']]>t)==close]
                neighbor_groups[name][f'nearest_gt_{t}={close}']=aggregate(group) if group else {'query_count':0}
    changes={'infonce4_to_lora2':validation_difference(validation['infonce_4'],validation['lora_2']),
        'infonce10_to_lora10':validation_difference(validation['infonce_10'],validation['lora_10']),
        'lora2_to10':validation_difference(validation['lora_2'],validation['lora_10'])}
    for e in range(1,11):changes[f'lora_{e-1}_to_{e}']=validation_difference(validation[f'lora_{e-1}'],validation[f'lora_{e}'])
    influence={}
    for name in ('infonce_4','lora_2','lora_10'):
        rows=validation[name]['per_task'];total=sum(r['reciprocal_rank'] for r in rows)
        influence[name]={'top_contributors':[{'instance_id':r['instance_id'],'rank':r['first_positive_rank'],'share_of_total_rr':r['reciprocal_rank']/total} for r in sorted(rows,key=lambda r:-r['reciprocal_rank'])[:5]],
            'by_repository':{repo:{'issues':sum(r['repository']==repo for r in rows),'contribution_to_all16_mrr':sum(r['reciprocal_rank'] for r in rows if r['repository']==repo)/16} for repo in sorted({r['repository'] for r in rows})}}
    paired={}
    for x,y in (('infonce_4','lora_2'),('infonce_10','lora_10')):
        pairs=list(zip(records[x],records[y]));paired[x+'_vs_'+y]={'rank_better':sum(b['target_rank']<a['target_rank'] for a,b in pairs),'rank_worse':sum(b['target_rank']>a['target_rank'] for a,b in pairs),'rank_tied':sum(b['target_rank']==a['target_rank'] for a,b in pairs)}
    out.mkdir(parents=True)
    for name,value in [('breakdowns',breakdowns),('curves',curves),('gradients',group_gradients),('weight_updates',updates),('neighbor_groups',neighbor_groups),('validation_changes',changes),('validation_influence',influence),('paired',paired)]:write(out/(name+'.json'),value)
    write(out/'per_query.json',[{'condition':name,**r} for name in ('infonce_4','lora_2','infonce_10','lora_10') for r in records[name]])
    with (out/'validation_per_issue.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(validation_rows[0]));w.writeheader();w.writerows(validation_rows)
    write(out/'cost.json',read(run/'cost.json'))
    write(out/'parameter_audit.json',sanity['parameter_audit'])
    write(out/'gradient_audit.json',{'updates':len(steps),'clipped_updates':sum(r['gradient_norm_before_clip']>1 for r in steps),
        'A_zero_gradient_steps':sum(r['gradient_groups']['lora_A']==0 for r in steps),
        'B_zero_gradient_steps':sum(r['gradient_groups']['lora_B']==0 for r in steps),
        'projection_zero_gradient_steps':sum(r['gradient_groups']['projection']==0 for r in steps),
        'all_finite':True,'constant_learning_rates_verified':[.0002,.001],
        'base_integrity_scope':'GPU sanity and audited training completion checked base fingerprint; local saved-result analysis does not reload/re-hash Qwen.'})
    assert all(sha256(Path(f).read_bytes())==h for f,h in hashes.items())
    write(out/'integrity.json',{'original_input_sha256':hashes,'unchanged':True,'checkpoints_verified':11,'original_epoch0_head_match':True,'all1460_batches_match':True,
        'encoder_inference_calls':0,'optimizer_steps':0,'report_only_failure_preserved':True,'report_repair_status':'complete'})
    print(json.dumps({'selected_epoch':best,'paired':paired,'weight_updates':updates,'influence':influence},indent=2))

if __name__=='__main__':main()
