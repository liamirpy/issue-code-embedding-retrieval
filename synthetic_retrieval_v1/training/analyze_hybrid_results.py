"""Analyze immutable hybrid results; no pretrained inference or training."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
import torch
from .dataset import FrozenQueryDataset,sha256
from .full_alignment import head_from_checkpoint,stability
from .hard_negative_loss import HardNegativeInfoNCE
from .diagnose_full_alignment import aggregate,validation_difference


def read(path):return json.loads(Path(path).read_text())
def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def step_arithmetic(row):
    gaps=np.asarray(row['positive_minus_negative_gaps'],dtype=np.float64)
    expected=float(np.logaddexp(0,-gaps/.01).mean())
    if not np.isclose(expected,row['ranking_loss'],rtol=2e-6,atol=2e-6):raise ValueError('Ranking loss/gap inconsistency')
    if not np.isclose(row['loss'],row['infonce_loss']+row['ranking_loss'],rtol=1e-6,atol=1e-6):raise ValueError('Combined loss differs from component sum')
    a=row['infonce_gradient_norm'];b=row['weighted_ranking_gradient_norm'];c=row['gradient_cosine']
    if not all(math.isfinite(x) for x in (a,b,c,row['gradient_norm_before_clip'])):raise ValueError('Nonfinite gradient diagnostics')
    norm=math.sqrt(max(0,a*a+b*b+2*a*b*c))
    if not np.isclose(norm,row['gradient_norm_before_clip'],rtol=1e-5,atol=1e-7):raise ValueError('Combined gradient norm differs from component geometry')
    return abs(expected-row['ranking_loss'])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run-dir','original-run','alignment-run','infonce-history','train-bundle','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args(argv);run=a.run_dir;out=a.output_dir
    if out.exists():raise ValueError('Fresh output directory required')
    sources=(run,a.original_run,a.alignment_run,a.infonce_history,a.train_bundle)
    if any(out.resolve().is_relative_to(x.resolve()) for x in sources):raise ValueError('Output overlaps original artifact')
    hashes={str(f.resolve()):sha256(f.read_bytes()) for base in sources for f in base.rglob('*') if f.is_file()}
    d=FrozenQueryDataset(a.train_bundle);samples={s.sample_id:s for s in d.samples};targets={t.inventory_entry_id:i for i,t in enumerate(d.targets)}
    criterion=HardNegativeInfoNCE(torch.tensor(d.candidate_vectors.copy()),d.targets)
    bank=criterion.infonce.candidate_vectors.double().numpy();bank/=np.linalg.norm(bank,axis=1,keepdims=True)
    steps=[json.loads(x) for x in (run/'steps.jsonl').read_text().splitlines()]
    original=[json.loads(x) for x in (a.original_run/'steps.jsonl').read_text().splitlines()]
    assert len(steps)==len(original)==1460
    errors=[];negatives=0
    for row,old in zip(steps,original):
        assert row['sample_ids']==old['sample_ids']
        errors.append(step_arithmetic(row))
        assert len(row['sample_ids'])==len(row['hard_negative_inventory_entry_ids'])==len(row['positive_negative_code_cosines'])
        for sid,nid,cos in zip(row['sample_ids'],row['hard_negative_inventory_entry_ids'],row['positive_negative_code_cosines']):
            i=samples[sid].target_index;j=targets[nid]
            assert j!=i and bool(criterion.infonce.candidate_mask[i,j])
            assert abs(float(bank[i]@bank[j])-cos)<1e-11
            negatives+=1
    assert negatives==11650
    revision=read(run/'epoch_0000/manifest.json')['model']['revision']
    h0,_=head_from_checkpoint(run/'epoch_0000',revision);o0,_=head_from_checkpoint(a.original_run/'epoch_0000',revision)
    assert all(torch.equal(x,y) for x,y in zip(h0.parameters(),o0.parameters()))
    summary=read(run/'summary.json');assert summary['status']=='complete' and summary['global_steps']==1460
    assert read(run/'run.json')['status']=='complete'
    for e in range(11):
        _,meta=head_from_checkpoint(run/f'epoch_{e:04d}',revision);assert meta['epoch']==e
    out.mkdir(parents=True)
    condition_rows={};breakdowns={};curves=[];validation_rows=[];changes={};all_query_rows=[]
    hybrid_epochs=[json.loads(x) for x in (run/'epochs.jsonl').read_text().splitlines()]
    original_epochs=read(run/'infonce_epochs.json')
    for method in ('infonce','alignment','hybrid'):
        previous=None
        for e in range(11):
            root=a.infonce_history if method=='infonce' else a.alignment_run if method=='alignment' else run
            filename=f'infonce_training_epoch_{e:04d}.json' if method=='infonce' else f'training_epoch_{e:04d}.json'
            report=read(root/filename);rows=report['per_query'];assert [r['sample_id'] for r in rows]==list(samples)
            for r in rows:assert r['inventory_entry_id']==d.targets[samples[r['sample_id']].target_index].inventory_entry_id
            name=f'{method}_{e}';condition_rows[name]=rows
            breakdowns[name]={'overall':aggregate(rows)}
            for field,group in (('query_type','by_query_type'),('repository','by_repository')):
                breakdowns[name][group]={key:aggregate([r for r in rows if r[field]==key]) for key in sorted({r[field] for r in rows})}
            val=original_epochs[e]['validation'] if method=='infonce' else read(root/f'validation_epoch_{e:04d}.json')
            assert len(val['per_task'])==16 and val['mapped_task_count']==15
            assert abs(sum(r['reciprocal_rank'] for r in val['per_task'])/16-val['mrr_all'])<1e-12
            for r in val['per_task']:validation_rows.append({'method':method,'epoch':e,'instance_id':r['instance_id'],'repository':r['repository'],'rank':r['first_positive_rank'],'rr':r['reciprocal_rank'],**{f'hit_at_{k}':r['hit_at_k'][str(k)] for k in (1,5,10)}})
            curves.append({'method':method,'epoch':e,'synthetic':breakdowns[name]['overall'],'validation_mrr':val['mrr_all'],'validation_hits':val['hit_at_k'],'stability':stability(previous,rows)})
            previous=rows
            if e in (1,4,10):all_query_rows.extend({'method':method,'epoch':e,**r} for r in rows)
    best=None;selected=None
    for e in hybrid_epochs:
        score=e['validation']['mrr_all']
        if best is None or score>best:best=score;selected=e['epoch']
    assert selected==summary['best_epoch']==1 and best==summary['best_score']
    original_val=read(run/'infonce_selected_validation.json')
    for x,y in ((1,10),(0,1),(1,6)):
        changes[f'hybrid_{x}_to_{y}']=validation_difference(read(run/f'validation_epoch_{x:04d}.json'),read(run/f'validation_epoch_{y:04d}.json'))
    changes['infonce4_to_hybrid1']=validation_difference(original_val,read(run/'validation_epoch_0001.json'))
    changes['infonce10_to_hybrid10']=validation_difference(original_epochs[10]['validation'],read(run/'validation_epoch_0010.json'))
    write(out/'breakdowns.json',breakdowns);write(out/'learning_curves.json',curves);write(out/'validation_changes.json',changes);write(out/'per_query_comparisons.json',all_query_rows)
    with (out/'validation_per_issue.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(validation_rows[0]));w.writeheader();w.writerows(validation_rows)
    paired={}
    for x,y in (('infonce_4','hybrid_1'),('infonce_10','hybrid_10')):
        rows=list(zip(condition_rows[x],condition_rows[y]));paired[x+'_vs_'+y]={'query_count':len(rows),
            'rank_better':sum(b['target_rank']<a['target_rank'] for a,b in rows),'rank_worse':sum(b['target_rank']>a['target_rank'] for a,b in rows),'rank_tied':sum(b['target_rank']==a['target_rank'] for a,b in rows),
            'signed_margin_better':sum(b['target_minus_best_competitor_margin']>a['target_minus_best_competitor_margin'] for a,b in rows)}
    write(out/'paired_comparisons.json',paired)
    gradient={'first_batch_ratio':steps[0]['ranking_to_infonce_gradient_ratio'],
        'clipped_updates':sum(s['gradient_norm_before_clip']>1 for s in steps),'total_updates':len(steps),
        'all_component_gradients_finite':True,'ratio_min':min(r['ranking_to_infonce_gradient_ratio'] for r in steps),'ratio_max':max(r['ranking_to_infonce_gradient_ratio'] for r in steps),
        'ranking_loss_from_logged_gaps_max_error':max(errors),'eligible_negative_selections_verified':negatives,
        'cannot_recompute_hardest_selection':'Projected queries/full per-step scores not stored; eligibility and recorded pair/loss arithmetic verified, not independent argmax recomputation.'}
    write(out/'gradient_audit.json',gradient)
    assert all(sha256(Path(f).read_bytes())==h for f,h in hashes.items())
    write(out/'integrity.json',{'original_input_sha256':hashes,'unchanged':True,'checkpoint_payloads_verified':11,'exact_epoch0_match':True,'all1460_minibatches_match':True,'optimizer_steps':0,'encoder_inference_calls':0,'negative_eligibility_checked':negatives,'status':'complete_saved_artifact_analysis'})
    print(json.dumps({'selected_epoch':selected,'gradient_audit':gradient,'paired':paired},indent=2))

if __name__=='__main__':main()
