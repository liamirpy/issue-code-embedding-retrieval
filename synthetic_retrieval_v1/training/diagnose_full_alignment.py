"""Saved-artifact diagnosis only: no encoder inference, optimizer, or held-out issues."""
from __future__ import annotations
import argparse,csv,json
from collections import Counter
from pathlib import Path
import numpy as np
from .dataset import FrozenQueryDataset,sha256
from .full_alignment import margins,stability,head_from_checkpoint
from .analyze_small_fit import unit


def read(path):return json.loads(Path(path).read_text())
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def aggregate(rows):
    return {'query_count':len(rows),'distinct_targets':len({r['inventory_entry_id'] for r in rows}),
        'hit_at_k':{str(k):sum(r['target_rank']<=k for r in rows)/len(rows) for k in (1,5,10)},
        'mrr':sum(1/r['target_rank'] for r in rows)/len(rows),
        'mean_target_cosine':float(np.mean([r['target_score'] for r in rows])),**margins(rows)}
def paired_alignment(a,b):
    if [r['sample_id'] for r in a]!=[r['sample_id'] for r in b]:raise ValueError('Pairing mismatch')
    greater=[(x,y) for x,y in zip(a,b) if y['target_score']>x['target_score']]
    return {'query_count':len(a),'higher_target_cosine':len(greater),
        'higher_cosine_but_worse_rank':sum(y['target_rank']>x['target_rank'] for x,y in greater),
        'higher_cosine_without_rank_improvement':sum(y['target_rank']>=x['target_rank'] for x,y in greater),
        'higher_cosine_but_not_rank1':sum(y['target_rank']>1 for x,y in greater),
        'higher_cosine_with_rank_improvement':sum(y['target_rank']<x['target_rank'] for x,y in greater),
        'mean_target_cosine_change':float(np.mean([y['target_score']-x['target_score'] for x,y in zip(a,b)]))}
def validation_difference(a,b):
    aa={r['instance_id']:r for r in a['per_task']};bb={r['instance_id']:r for r in b['per_task']}
    if set(aa)!=set(bb):raise ValueError('Validation membership changed')
    return sorted([{'instance_id':key,'repository':aa[key]['repository'],
        'rank_before':aa[key]['first_positive_rank'],'rank_after':bb[key]['first_positive_rank'],
        'rr_before':aa[key]['reciprocal_rank'],'rr_after':bb[key]['reciprocal_rank'],
        'contribution_to_all_mrr_change':(bb[key]['reciprocal_rank']-aa[key]['reciprocal_rank'])/len(aa)} for key in aa],key=lambda r:r['contribution_to_all_mrr_change'])
def csv_rows(path,rows):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('run-dir','original-run','train-bundle','output-dir'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--infonce-predictions',type=Path)
    args=parser.parse_args(argv);run=args.run_dir;out=args.output_dir
    if out.exists():raise ValueError('Fresh diagnostic output required')
    for source in (run,args.original_run,args.train_bundle):
        if out.resolve().is_relative_to(source.resolve()):raise ValueError('Output overlaps original inputs')
    bases=[run,args.original_run,args.train_bundle]+([args.infonce_predictions] if args.infonce_predictions else [])
    inputs=[f for base in bases for f in base.rglob('*') if f.is_file()]
    hashes={str(f.resolve()):sha256(f.read_bytes()) for f in inputs}
    d=FrozenQueryDataset(args.train_bundle)
    summary=read(run/'summary.json');assert summary['status']=='complete' and summary['global_steps']==1460
    training={f'alignment_epoch_{e}':read(run/f'training_epoch_{e:04d}.json') for e in range(11)}
    training['infonce_epoch_4']=read(run/'infonce_selected_training.json')
    if args.infonce_predictions:
        for e in range(11):training[f'infonce_epoch_{e}']=read(args.infonce_predictions/f'infonce_training_epoch_{e:04d}.json')
    samples={s.sample_id:s for s in d.samples};expected=[s.sample_id for s in d.samples]
    for name,report in training.items():
        rows=report['per_query'];assert [r['sample_id'] for r in rows]==expected
        for r in rows:
            target=d.targets[samples[r['sample_id']].target_index]
            assert target.inventory_entry_id==r['inventory_entry_id'] and target.function_id==r['target_function_id']
            assert abs(r['target_score']-r['best_competitor_score']-r['target_minus_best_competitor_margin'])<1e-12
        assert abs(aggregate(rows)['mrr']-report['overall']['mrr'])<1e-12
    revision=read(run/'epoch_0000/manifest.json')['model']['revision']
    first,_=head_from_checkpoint(run/'epoch_0000',revision);original,_=head_from_checkpoint(args.original_run/'epoch_0000',revision)
    import torch
    assert all(torch.equal(a,b) for a,b in zip(first.parameters(),original.parameters()))
    for e in range(11):head_from_checkpoint(run/f'epoch_{e:04d}',revision)
    logged=[json.loads(x) for x in (run/'steps.jsonl').read_text().splitlines()]
    oldsteps=[json.loads(x) for x in (args.original_run/'steps.jsonl').read_text().splitlines()]
    assert len(logged)==len(oldsteps)==1460 and all(a['sample_ids']==b['sample_ids'] for a,b in zip(logged,oldsteps))
    out.mkdir(parents=True)
    bank=unit(d.candidate_vectors);neighbor={}
    for i,t in enumerate(d.targets):
        ids=[j for j,u in enumerate(d.targets) if j!=i and u.repository==t.repository]
        j=min(ids,key=lambda j:(-float(bank[j]@bank[i]),d.targets[j].function_id,d.targets[j].inventory_entry_id))
        ids_nonclone=[j for j in ids if not set(t.code_review_group_ids)&set(d.targets[j].code_review_group_ids)]
        k=min(ids_nonclone,key=lambda j:(-float(bank[j]@bank[i]),d.targets[j].function_id,d.targets[j].inventory_entry_id))
        neighbor[t.inventory_entry_id]={'target_function_id':t.function_id,'nearest_function_id':d.targets[j].function_id,'nearest_inventory_entry_id':d.targets[j].inventory_entry_id,
            'nearest_cosine':float(bank[i]@bank[j]),'nearest_clone_proxy':bool(set(t.code_review_group_ids)&set(d.targets[j].code_review_group_ids)),
            'nearest_nonclone_function_id':d.targets[k].function_id,'nearest_nonclone_cosine':float(bank[i]@bank[k])}
    write(out/'code_neighbors.json',neighbor)
    breakdown={};all_rows=[]
    for condition,report in training.items():
        rows=report['per_query'];breakdown[condition]={'overall':aggregate(rows),'by_query_type':{},'by_repository':{}}
        for field,group in (('query_type','by_query_type'),('repository','by_repository')):
            for value in sorted({r[field] for r in rows}):breakdown[condition][group][value]=aggregate([r for r in rows if r[field]==value])
        if condition in ('infonce_epoch_4','infonce_epoch_10','alignment_epoch_1','alignment_epoch_10'):
            all_rows.extend({'condition':condition,**r,**neighbor[r['inventory_entry_id']]} for r in rows)
    write(out/'breakdowns.json',breakdown);write(out/'per_query_selected_and_final.json',all_rows)
    reference=training['infonce_epoch_4']['per_query'];pair_analysis={};closeness={}
    for condition in ('alignment_epoch_1','alignment_epoch_10'):
        rows=training[condition]['per_query'];pair_analysis[condition]=paired_alignment(reference,rows)
        pair_analysis[condition]['by_query_type']={kind:paired_alignment([r for r in reference if r['query_type']==kind],[r for r in rows if r['query_type']==kind]) for kind in sorted({r['query_type'] for r in rows})}
    for condition in ['infonce_epoch_4','alignment_epoch_1','alignment_epoch_10']+(['infonce_epoch_10'] if args.infonce_predictions else []):
        rows=training[condition]['per_query'];groups={}
        for threshold in (.99,.999,.9999):
            for close in (True,False):
                subset=[r for r in rows if (neighbor[r['inventory_entry_id']]['nearest_cosine']>threshold)==close]
                groups[f'nearest_gt_{threshold}={close}']={'query_count':len(subset),'distinct_target_count':len({r['inventory_entry_id'] for r in subset}),
                    'rank1_failure_count':sum(r['target_rank']>1 for r in subset),'failure_rate':sum(r['target_rank']>1 for r in subset)/len(subset) if subset else None}
        closeness[condition]=groups
    if args.infonce_predictions:
        matched={str(e):paired_alignment(training[f'infonce_epoch_{e}']['per_query'],training[f'alignment_epoch_{e}']['per_query']) for e in range(11)}
        write(out/'matched_epoch_alignment_vs_rank.json',matched)
        old_reference=read(run/'infonce_selected_training.json')['per_query']
        new_reference=training['infonce_epoch_4']['per_query']
        write(out/'recovered_prediction_checks.json',{
            'epoch4_rank_differences':sum(a['target_rank']!=b['target_rank'] for a,b in zip(old_reference,new_reference)),
            'epoch4_max_target_score_difference':max(abs(a['target_score']-b['target_score']) for a,b in zip(old_reference,new_reference)),
            'epoch0_rank_differences_between_runs':sum(a['target_rank']!=b['target_rank'] for a,b in zip(training['infonce_epoch_0']['per_query'],training['alignment_epoch_0']['per_query']))})
    write(out/'alignment_vs_rank.json',pair_analysis);write(out/'neighbor_failure_association.json',closeness)
    vals={f'alignment_epoch_{e}':read(run/f'validation_epoch_{e:04d}.json') for e in range(11)}
    oldepochs=read(run/'infonce_epochs.json')
    for row in oldepochs:vals[f'infonce_epoch_{row["epoch"]}']=row['validation']
    validation_rows=[]
    for name,report in vals.items():
        for row in report['per_task']:
            validation_rows.append({'condition':name,'instance_id':row['instance_id'],'repository':row['repository'],'best_positive_rank':row['first_positive_rank'],
                'reciprocal_rank':row['reciprocal_rank'],**{f'hit_at_{k}':row['hit_at_k'][str(k)] for k in (1,5,10)}})
    csv_rows(out/'validation_per_issue.csv',validation_rows)
    changes={'alignment_epoch1_to10':validation_difference(vals['alignment_epoch_1'],vals['alignment_epoch_10']),
             'alignment_epoch1_vs_infonce4':validation_difference(vals['infonce_epoch_4'],vals['alignment_epoch_1']),
             'alignment_epoch1_vs_epoch8':validation_difference(vals['alignment_epoch_1'],vals['alignment_epoch_8'])}
    for e in range(1,11):changes[f'alignment_{e-1}_to_{e}']=validation_difference(vals[f'alignment_epoch_{e-1}'],vals[f'alignment_epoch_{e}'])
    for e in range(1,11):changes[f'infonce_{e-1}_to_{e}']=validation_difference(vals[f'infonce_epoch_{e-1}'],vals[f'infonce_epoch_{e}'])
    write(out/'validation_changes.json',changes)
    composition={}
    for name,v in vals.items():
        composition[name]={}
        for repo in sorted({r['repository'] for r in v['per_task']}):
            rows=[r for r in v['per_task'] if r['repository']==repo]
            composition[name][repo]={'issue_count':len(rows),'mrr':sum(r['reciprocal_rank'] for r in rows)/len(rows),'contribution_to_all16_mrr':sum(r['reciprocal_rank'] for r in rows)/16}
        ordered=sorted(v['per_task'],key=lambda r:-r['reciprocal_rank']);total=sum(r['reciprocal_rank'] for r in ordered)
        composition[name]['top_contributors']=[{'instance_id':r['instance_id'],'rr':r['reciprocal_rank'],'share_of_total_rr':r['reciprocal_rank']/total} for r in ordered[:5]]
    write(out/'validation_composition.json',composition)
    curves=[]
    for e in range(11):
        for method,report,online_loss in [('alignment',training[f'alignment_epoch_{e}'],None if e==0 else sum(r['loss']*len(r['sample_ids']) for r in logged if r['epoch']==e)/1165),('infonce',training.get(f'infonce_epoch_{e}'),oldepochs[e]['train_loss'])]:
            val=vals[f'{method}_epoch_{e}'];a=aggregate(report['per_query']) if report else None
            curves.append({'method':method,'epoch':e,'online_objective_loss':online_loss,'synthetic_metrics_origin':'saved query-level predictions' if report else 'not recorded; not recomputed',
                **{f'synthetic_hit_at_{k}':a['hit_at_k'][str(k)] if a else None for k in (1,5,10)},'synthetic_mrr':a['mrr'] if a else None,'mean_target_cosine':a['mean_target_cosine'] if a else None,
                'median_signed_margin':a['margin_quantiles']['median'] if a else None,'validation_mrr_all':val['mrr_all'],'validation_mrr_covered':val['mrr_covered'],
                **{f'validation_hit_at_{k}':val['hit_at_k'][str(k)] for k in (1,5,10)}})
    csv_rows(out/'learning_curves.csv',curves);write(out/'learning_curves.json',curves)
    # Exploratory case selection only, not a statistically representative sample.
    a={r['sample_id']:r for r in reference};b={r['sample_id']:r for r in training['alignment_epoch_10']['per_query']};chosen={}
    def choose(pool,key,label,count=1):
        n=0
        for sid in sorted(pool,key=lambda sid:(-key(sid),sid)):
            if sid in chosen:continue
            chosen[sid]=label;n+=1
            if n==count:break
    for kind in sorted({s.query_type for s in d.samples}):
        pool=[sid for sid in a if a[sid]['query_type']==kind]
        choose(pool,lambda sid:1/a[sid]['target_rank']-1/b[sid]['target_rank'],'InfoNCE reciprocal-rank advantage')
        choose(pool,lambda sid:1/b[sid]['target_rank']-1/a[sid]['target_rank'],'Alignment-10 reciprocal-rank advantage')
        choose([sid for sid in pool if b[sid]['target_score']>.95 and b[sid]['target_rank']>10],lambda sid:b[sid]['target_rank'],'High target cosine >0.95, rank >10')
        choose([sid for sid in pool if b[sid]['target_rank']>1],lambda sid:neighbor[b[sid]['inventory_entry_id']]['nearest_nonclone_cosine'],'Close nonclone code neighbor')
    for repo in sorted({r['repository'] for r in reference}):
        choose([sid for sid in a if a[sid]['repository']==repo],lambda sid:abs(1/a[sid]['target_rank']-1/b[sid]['target_rank']),'Additional repository coverage',2)
    cases=[]
    align1={r['sample_id']:r for r in training['alignment_epoch_1']['per_query']}
    for number,(sid,reason) in enumerate(chosen.items(),1):
        cases.append({'case_id':f'D{number:02d}','selection_reason':reason,'sample_id':sid,'query':samples[sid].query,'query_type':samples[sid].query_type,
            'infonce4':a[sid],'alignment1':align1[sid],'alignment10':b[sid],'code_neighbor':neighbor[a[sid]['inventory_entry_id']]})
    write(out/'representative_cases.json',cases)
    assert all(sha256(Path(f).read_bytes())==digest for f,digest in hashes.items())
    write(out/'integrity.json',{'original_input_sha256':hashes,'unchanged':True,'all_alignment_checkpoint_payloads_restored_and_verified':True,'original_epoch0_exactly_matches':True,'all1460_sample_batches_match':True,'inference_calls':0,'optimizer_steps':0,'metric_origin':'derived from existing saved predictions only; code cosines newly computed from unchanged bank'})
    print(json.dumps({'paired':pair_analysis,'case_count':len(cases)},indent=2))

if __name__=='__main__':main()
