"""One prespecified InfoNCE + hard-negative experiment; no final groups."""
from __future__ import annotations
import argparse,json,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .full_alignment import preflight,verify_batch_order,margins,stability,select_best
from .checkpoint import load_projection_checkpoint,save_projection_checkpoint
from .dataset import FrozenQueryDataset,sha256
from .diagnose_training import score_training_retrieval
from .evaluate import _identity
from .model import ProjectionQueryEncoder
from .tokenization import QueryBatchTokenizer
from .trainer import _write_json,_append,_validate
from .validation import load_validation_bundle
from .hard_negative_loss import (HardNegativeInfoNCE,gradient_contributions,require_gradient_sanity,
    RANKING_WEIGHT,RANKING_TEMPERATURE,MIN_GRADIENT_NORM,MIN_GRADIENT_RATIO,MAX_GRADIENT_RATIO)

PROTOCOL={'lambda':RANKING_WEIGHT,'ranking_temperature':RANKING_TEMPERATURE,'infonce_temperature':.07,
    'margin':None,'extra_negative_exclusions':None,'negative_ties':'descending float32 normalized cosine, then function ID and inventory ID',
    'sanity_first_training_batch_before_update':{'minimum_component_gradient_norm':MIN_GRADIENT_NORM,
        'weighted_ranking_to_infonce_gradient_ratio_range':[MIN_GRADIENT_RATIO,MAX_GRADIENT_RATIO],
        'failure_action':'stop and report; never tune settings automatically'},
    'temperature_rationale':'0.01 is a prespecified scale emphasizing small cosine gaps relative to 0.07; not selected by retrieval or validation performance',
    'known_limit':'eligible negatives may contain unknown alternative positives; hard mining reweights existing InfoNCE supervision'}

def read(path):return json.loads(Path(path).read_text())

def summarize_components(records):
    if not records:return {'queries':0,'infonce':None,'ranking':None,'total':None}
    counts=[len(r['sample_ids']) for r in records];count=sum(counts)
    weighted=lambda key:sum(r[key]*n for r,n in zip(records,counts))/count
    cosines=[x for r in records for x in r['positive_negative_code_cosines']]
    gaps=[x for r in records for x in r['positive_minus_negative_gaps']]
    return {'queries':count,'infonce':weighted('infonce_loss'),'ranking':weighted('ranking_loss'),'total':weighted('loss'),
        'mean_infonce_gradient_norm':weighted('infonce_gradient_norm'),
        'mean_weighted_ranking_gradient_norm':weighted('weighted_ranking_gradient_norm'),
        'gradient_ratio_min':min(r['ranking_to_infonce_gradient_ratio'] for r in records),
        'gradient_ratio_max':max(r['ranking_to_infonce_gradient_ratio'] for r in records),
        'gradient_ratio_query_weighted_mean':weighted('ranking_to_infonce_gradient_ratio'),
        'gap_quantiles':dict(zip(('min','p05','median','p95','max'),map(float,np.quantile(gaps,[0,.05,.5,.95,1])))),
        'selected_negative_code_cosine_above':{str(t):sum(x>t for x in cosines) for t in (.99,.999,.9999)},
        'selected_negative_code_cosine_fractions':{str(t):sum(x>t for x in cosines)/count for t in (.99,.999,.9999)}}

def train(args, ready):
    settings,selected,initial_meta,config,d,v,trace,hashes=ready
    device=torch.device(config.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise ValueError('This run needs the original CUDA environment')
    # Preserve original encoder loading, tokenizer and head dtype. Restore exact
    # epoch-zero weights, independent of any incidental RNG use by loading.
    torch.manual_seed(config.seed)
    batcher=QueryBatchTokenizer.from_pretrained(revision=settings['revision'],max_length=settings['max_length'],instruction=settings['instruction'],local_files_only=True)
    model=ProjectionQueryEncoder.from_pretrained(revision=settings['revision'],device=device,dtype=torch.bfloat16,local_files_only=True)
    load_projection_checkpoint(args.original_run/'epoch_0000',model)
    if sum(p.numel() for p in model.trainable_parameters())!=262400:raise ValueError('Unexpected trainable size')
    if any(p.requires_grad for p in model.encoder.parameters()):raise ValueError('Encoder is not frozen')
    generator=torch.Generator(device='cpu').manual_seed(config.seed)
    loader=DataLoader(d,batch_size=config.batch_size,shuffle=True,drop_last=False,num_workers=0,collate_fn=batcher,generator=generator)
    optimizer=torch.optim.AdamW(model.trainable_parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
    criterion=HardNegativeInfoNCE(torch.tensor(d.candidate_vectors.copy()),d.targets).to(device)
    component_epochs=[]
    out=args.output_dir;out.parent.mkdir(parents=True,exist_ok=True);out.mkdir()
    provenance={**initial_meta['provenance'],'objective':'InfoNCE_plus_hard_negative_logistic',
        'hybrid_protocol':PROTOCOL,'original_run_input_sha256':hashes,
        'initial_checkpoint_sha256':_identity(args.original_run/'epoch_0000'),
        'cache_policy':'No complete verified feature cache supplied. Preserve live original minibatch contexts; 20-example cache has different batching and is not substituted.',
        'source_sha256':{name:sha256((Path(__file__).parent/name).read_bytes()) for name in ('full_hybrid.py','hard_negative_loss.py','loss.py','full_alignment.py','diagnose_training.py','validation.py','model.py','tokenization.py')}}
    _write_json(out/'run.json',{'status':'running','config':asdict(config),'provenance':provenance})
    steps=0;best_score=None;best_epoch=None;previous=None;epoch_rows=[];start=time.perf_counter()
    try:
        # Compare selected original checkpoint using exactly the shared evaluator.
        load_projection_checkpoint(args.original_run/'epoch_0004',model)
        baseline_train=score_training_retrieval(model,batcher,d,batch_size=8,detailed_scores=True)
        baseline_train['overall'].update(margins(baseline_train['per_query']))
        for group,field in (('by_query_type','query_type'),('by_repository','repository')):
            for key in baseline_train[group]:
                baseline_train[group][key].update(margins([r for r in baseline_train['per_query'] if r[field]==key]))
        baseline_validation,_=_validate(model,batcher,v,8)
        _write_json(out/'infonce_selected_training.json',baseline_train)
        _write_json(out/'infonce_selected_validation.json',baseline_validation)
        _write_json(out/'infonce_epochs.json', [json.loads(line) for line in (args.original_run/'epochs.jsonl').read_text().splitlines()])
        _write_json(out/'baseline_reproduction.json', {
            'saved_validation_mrr_all': selected['validation']['mrr_all'],
            'recomputed_validation_mrr_all': baseline_validation['mrr_all'],
            'absolute_validation_mrr_difference': abs(selected['validation']['mrr_all']-baseline_validation['mrr_all']),
            'note': 'Original artifacts are preserved; baseline predictions are recomputed with the identical shared evaluator.'})
        load_projection_checkpoint(args.original_run/'epoch_0000',model)
        for epoch in range(11):
            weighted=0.;seen=0;epoch_parts=[]
            if epoch:
                model.train()
                expected=[r for r in trace if r['epoch']==epoch]
                for number,batch in enumerate(loader):
                    verify_batch_order(batch['sample_ids'],expected[number]['sample_ids'])
                    optimizer.zero_grad(set_to_none=True)
                    predicted=model(input_ids=batch['input_ids'].to(device),attention_mask=batch['attention_mask'].to(device))
                    parts=criterion.components(predicted,batch['target_indices'])
                    contributions=gradient_contributions(parts,model.projection.parameters())
                    if contributions['ranking_to_infonce_gradient_ratio'] is None:raise ValueError('Undefined gradient ratio; stop without tuning')
                    if steps==0:
                        _write_json(out/'first_batch_gradient_sanity.json',{'protocol':PROTOCOL,**contributions})
                        require_gradient_sanity(contributions)
                        print(f"First-batch gradient sanity passed: ranking/InfoNCE={contributions['ranking_to_infonce_gradient_ratio']:.6g}",flush=True)
                    loss=parts['total']
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(list(model.trainable_parameters()),1.,error_if_nonfinite=True)
                    optimizer.step();steps+=1
                    if any(not torch.isfinite(p).all() for p in model.projection.parameters()):raise ValueError('Nonfinite projection')
                    count=len(batch['sample_ids']);weighted+=float(loss.detach())*count;seen+=count
                    negative_indices=parts['negative_indices'].detach().cpu().tolist()
                    code_cosines=parts['positive_negative_code_cosines'].detach().cpu().tolist()
                    rec={'epoch':epoch,'step':number+1,'global_step':steps,'sample_ids':list(batch['sample_ids']),
                        'loss':float(loss.detach()),'infonce_loss':float(parts['infonce'].detach()),
                        'ranking_loss':float(parts['ranking'].detach()),'gradient_norm_before_clip':float(norm),
                        **contributions,'positive_minus_negative_gaps':parts['gaps'].detach().cpu().tolist(),
                        'positive_negative_code_cosines':code_cosines,
                        'hard_negative_inventory_entry_ids':[d.targets[j].inventory_entry_id for j in negative_indices],
                        'hard_negative_function_ids':[d.targets[j].function_id for j in negative_indices],
                        'mean_positive_score':float(parts['positive_scores'].detach().mean()),
                        'mean_hard_negative_score':float(parts['negative_scores'].detach().mean())}
                    _append(out/'steps.jsonl',rec);epoch_parts.append(rec)
            training=score_training_retrieval(model,batcher,d,batch_size=8,detailed_scores=True)
            val,score=_validate(model,batcher,v,8)
            rows=training['per_query']
            extra={'overall':margins(rows),'by_query_type':{k:margins([r for r in rows if r['query_type']==k]) for k in sorted({r['query_type'] for r in rows})},
                   'by_repository':{k:margins([r for r in rows if r['repository']==k]) for k in sorted({r['repository'] for r in rows})}}
            for name in ('overall','by_query_type','by_repository'):
                if name=='overall':training[name].update(extra[name])
                else:
                    for key in training[name]:training[name][key].update(extra[name][key])
            change=stability(previous,rows);previous=rows
            component_summary=summarize_components(epoch_parts)
            component_epochs.append({'epoch':epoch,**component_summary})
            _write_json(out/'component_epochs.json',component_epochs)
            checkpoint=f'epoch_{epoch:04d}'
            save_projection_checkpoint(out/checkpoint,model,metadata={'epoch':epoch,'global_steps':steps,'config':asdict(config),'provenance':provenance,'validation':val,'train_loss':weighted/seen if seen else None})
            _write_json(out/f'training_epoch_{epoch:04d}.json',training)
            _write_json(out/f'validation_epoch_{epoch:04d}.json',val)
            row={'epoch':epoch,'global_steps':steps,'train_loss':weighted/seen if seen else None,'synthetic':{k:w for k,w in training.items() if k!='per_query'},'validation':{k:w for k,w in val.items() if k!='per_task'},'stability':change,'loss_components':component_summary}
            _append(out/'epochs.jsonl',row);epoch_rows.append(row)
            if select_best(best_score,score):
                best_epoch,best_score=epoch,score
                _write_json(out/'best.json',{'epoch':epoch,'checkpoint':checkpoint,'selection_metric':'mrr_all','selection_score':score,'ties':'retain earliest, including epoch zero'})
            print(f'epoch {epoch}/10: synthetic MRR={training["overall"]["mrr"]:.6f}; Hit@1={training["overall"]["hit_at_k"]["1"]:.4f}; validation MRR={score:.6f}; best={best_epoch}',flush=True)
        if any(sha256(Path(p).read_bytes())!=h for p,h in hashes.items()):raise ValueError('An original input changed')
        FrozenQueryDataset(args.train_bundle);load_validation_bundle(args.validation_bundle)
        chosen=json.loads((out/f'training_epoch_{best_epoch:04d}.json').read_text())
        chosen_val=json.loads((out/f'validation_epoch_{best_epoch:04d}.json').read_text())
        comparison={'original_infonce':{'selected_epoch':4,'own_online_training_loss':selected['train_loss'],'training':baseline_train['overall'],'validation':{k:baseline_validation[k] for k in ('mrr_all','mrr_covered','hit_at_k')}},
                    'hybrid':{'selected_epoch':best_epoch,'own_online_training_loss':epoch_rows[best_epoch]['train_loss'],'training':chosen['overall'],'validation':{k:chosen_val[k] for k in ('mrr_all','mrr_covered','hit_at_k')}}}
        comparison['cosine_alignment']=read(args.alignment_run/'comparison.json')['cosine_alignment']
        _write_json(out/'comparison.json',comparison)
        summary={'status':'complete','epochs_completed':10,'global_steps':steps,'best_epoch':best_epoch,'best_score':best_score,'best_checkpoint':f'epoch_{best_epoch:04d}','selection_metric':'mrr_all','wall_seconds':time.perf_counter()-start,'original_inputs_unchanged':True}
        make_report(args,out,comparison,epoch_rows,component_epochs)
        _write_json(out/'summary.json',summary)
        _write_json(out/'run.json',{'status':'complete','config':asdict(config),'provenance':provenance})
    except BaseException as error:
        _write_json(out/'run.json',{'status':'failed','error':str(error),'global_steps':steps,'config':asdict(config),'provenance':provenance})
        raise
    print(f'Saved controlled hybrid experiment: {out}',flush=True)


def make_report(args,out,comparison,epochs,components):
    info=comparison['original_infonce'];align=comparison['cosine_alignment'];hybrid=comparison['hybrid']
    lines=['# Controlled InfoNCE + hard-negative experiment','','Fixed lambda=1, ranking temperature=0.01, no cosine margin. Original initialization, seed, ten epochs and batch trace are preserved.','',
        '| Metric | InfoNCE | Alignment | Hybrid |','|---|---:|---:|---:|']
    lines.append('| Selected epoch | '+' | '.join(str(c['selected_epoch']) for c in (info,align,hybrid))+' |')
    for key in ('1','5','10'):lines.append(f'| Synthetic Hit@{key} | '+' | '.join(f"{c['training']['hit_at_k'][key]:.6f}" for c in (info,align,hybrid))+' |')
    lines.append('| Synthetic MRR | '+' | '.join(f"{c['training']['mrr']:.6f}" for c in (info,align,hybrid))+' |')
    for key in ('1','5','10'):lines.append(f'| Development Hit@{key} | '+' | '.join(f"{c['validation']['hit_at_k'][key]:.6f}" for c in (info,align,hybrid))+' |')
    lines.append('| Development MRR | '+' | '.join(f"{c['validation']['mrr_all']:.6f}" for c in (info,align,hybrid))+' |')
    matched=[];previous_info=None;previous_hybrid=None
    for epoch in range(11):
        original=read(args.infonce_history/f'infonce_training_epoch_{epoch:04d}.json')
        current=read(out/f'training_epoch_{epoch:04d}.json')
        matched.append({'epoch':epoch,'infonce':original['overall'],'hybrid':current['overall'],
            'infonce_stability':stability(previous_info,original['per_query']),
            'hybrid_stability':stability(previous_hybrid,current['per_query'])})
        previous_info=original['per_query'];previous_hybrid=current['per_query']
    _write_json(out/'matched_epochs.json',{'epochs':matched})
    lines+=['','## Matched training budgets','','| Epoch | InfoNCE synthetic MRR | Hybrid synthetic MRR | Hybrid development MRR |','|---|---:|---:|---:|']
    for row,e in zip(matched,epochs):lines.append(f"| {row['epoch']} | {row['infonce']['mrr']:.6f} | {row['hybrid']['mrr']:.6f} | {e['validation']['mrr_all']:.6f} |")
    _write_json(out/'neighbor_analysis.json',neighbor_analysis(args,out,hybrid['selected_epoch']))
    lines+=['','## Component diagnostics','','| Epoch | InfoNCE loss | Ranking loss | Total | Weighted ranking / InfoNCE gradient norm | Hard-negative cosine >0.9999 |','|---|---:|---:|---:|---:|---:|']
    for c in components[1:]:lines.append(f"| {c['epoch']} | {c['infonce']:.6f} | {c['ranking']:.6f} | {c['total']:.6f} | {c['gradient_ratio_query_weighted_mean']:.6f} | {c['selected_negative_code_cosine_fractions']['0.9999']:.2%} |")
    train_gain=hybrid['training']['mrr']>info['training']['mrr'];val_gain=hybrid['validation']['mrr_all']>info['validation']['mrr_all']
    if train_gain and val_gain:interpretation='Both selected-checkpoint synthetic and development MRR improved. This is promising for this fixed-seed development comparison, not proof of real-bug localization or generalization.'
    elif train_gain:interpretation='Selected-checkpoint synthetic MRR improved without a development-MRR gain. Training-fit improvement does not establish better transfer.'
    elif val_gain:interpretation='Selected-checkpoint development MRR improved without a synthetic-MRR gain. Inspect per-issue influence and trajectory before attributing this to better discrimination.'
    else:interpretation='The hybrid did not improve selected-checkpoint synthetic or development MRR. Report this result without changing lambda, temperature or training budget.'
    lines+=['','## Interpretation','',interpretation,'',
        'The ranking term reweights the hardest member of the existing InfoNCE negative pool; it is not new relevance supervision. Clone exclusions match InfoNCE exactly; no extra alternatives were excluded. Unknown alternative positives may be selected. Float32 training hard-negative scoring uses lexical ties; official unmasked ranking uses the existing float64 scoring. These can differ near ties, and clone masks are intentionally training-only.','',
        'Selection uses all-16 development MRR and retains the earliest tie including epoch zero. One issue has no mapped positive and remains in the denominator; the covered-only metrics remain separate. Three Requests issues are related, and a few issues can dominate selection. Per-issue ranks/Hit@k are retained for every epoch; this small repeatedly used development set warrants caution.','',
        'All component gradient norms refer to unclipped projection gradients on each actual minibatch; the update clips the combined gradient at 1.0. The prespecified sanity gate is applied before the first optimizer step. Full gaps, hard-negative IDs, code similarities and gradient contributions are in steps.jsonl; the first-batch gate is in first_batch_gradient_sanity.json. A small cosine gap can still imply a weak gradient when code vectors nearly coincide.','',
        'Unmasked margins, rank-1 rates, repository/query-type breakdowns and all query predictions are retained in training_epoch_XXXX.json. neighbor_analysis.json compares selected heads and epoch-10 heads in close-neighbor strata, with fixed code vectors. matched_epochs.json separates target-rank, top-1 and rank-1-correctness changes. Associations are descriptive and confounded by target difficulty and repeated targets.','',
        'Neither familiar-repository nor Rich final groups were loaded or evaluated. No further lambda search, objective change, data generation or architecture experiment is launched. Original artifacts and frozen data are verified unchanged at completion.','']
    (out/'report.md').write_text('\n'.join(lines)+'\n')

def neighbor_analysis(args,out,best):
    dataset=FrozenQueryDataset(args.train_bundle)
    bank=dataset.candidate_vectors.astype(np.float64);bank/=np.linalg.norm(bank,axis=1,keepdims=True)
    closest={}
    for i,target in enumerate(dataset.targets):
        values=[float(bank[i]@bank[j]) for j,t in enumerate(dataset.targets) if j!=i and t.repository==target.repository]
        closest[target.inventory_entry_id]=max(values)
    references={'infonce_selected':read(args.alignment_run/'infonce_selected_training.json'),
        'hybrid_selected':read(out/f'training_epoch_{best:04d}.json'),
        'infonce_epoch10':read(args.infonce_history/'infonce_training_epoch_0010.json'),
        'hybrid_epoch10':read(out/'training_epoch_0010.json')}
    result={}
    for name,report in references.items():
        rows=report['per_query'];result[name]={}
        for t in (.99,.999,.9999):
            for close in (True,False):
                group=[r for r in rows if (closest[r['inventory_entry_id']]>t)==close]
                result[name][f'nearest_gt_{t}={close}']={'query_count':len(group),'distinct_targets':len({r['inventory_entry_id'] for r in group}),
                    'hit_at_1':sum(r['target_rank']==1 for r in group)/len(group) if group else None,
                    'mrr':sum(1/r['target_rank'] for r in group)/len(group) if group else None,
                    'mean_signed_margin':float(np.mean([r['target_minus_best_competitor_margin'] for r in group])) if group else None}
    return result

def prepare(args):
    ready=preflight(args.original_run,args.train_bundle,args.validation_bundle,args.output_dir)
    for source in (args.alignment_run,args.infonce_history):
        if args.output_dir.resolve().is_relative_to(source.resolve()):raise ValueError('Output overlaps a reference run')
    reference_provenance=read(args.alignment_run/'run.json')['provenance']
    if reference_provenance['training_bundle_manifest_sha256']!=ready[1]['provenance']['training_bundle_manifest_sha256']:
        raise ValueError('Alignment reference uses different training data')
    if read(args.alignment_run/'summary.json').get('status')!='complete' or read(args.alignment_run/'summary.json').get('best_epoch')!=1:raise ValueError('Expected completed fixed alignment reference')
    if read(args.infonce_history/'summary.json').get('status')!='complete':raise ValueError('Read-only InfoNCE history is required')
    reference=read(args.alignment_run/'comparison.json')
    if reference['original_infonce']['validation']['mrr_all']!=ready[1]['validation']['mrr_all']:raise ValueError('Reference validation differs')
    expected=[s.sample_id for s in ready[4].samples]
    expected_targets=[ready[4].targets[s.target_index].inventory_entry_id for s in ready[4].samples]
    files=[args.alignment_run/'comparison.json',args.alignment_run/'summary.json',args.alignment_run/'run.json',args.alignment_run/'infonce_selected_training.json',args.infonce_history/'summary.json']
    for epoch in range(11):
        path=args.infonce_history/f'infonce_training_epoch_{epoch:04d}.json';report=read(path)
        if [r['sample_id'] for r in report['per_query']]!=expected:raise ValueError('Original history rows differ')
        if [r['inventory_entry_id'] for r in report['per_query']]!=expected_targets:raise ValueError('Original history target IDs differ')
        files.append(path)
    for path in files:ready[7][str(path.resolve())]=sha256(path.read_bytes())
    return ready

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('original-run','train-bundle','validation-bundle','alignment-run','infonce-history','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--dry-run',action='store_true');args=p.parse_args(argv)
    try:
        ready=prepare(args)
        if args.dry_run:
            print(json.dumps({'mode':'dry_run','training_queries':len(ready[4]),'candidate_functions':len(ready[4].targets),'validation_tasks':len(ready[5].tasks),'initialization':'exact original epoch_0000','config':asdict(ready[3]),'protocol':PROTOCOL,'input_sha256':ready[7],'encoder_loaded':False,'optimizer_steps':0,'output_created':False},indent=2));return 0
        train(args,ready)
    except (ValueError,OSError,RuntimeError) as error:p.exit(1,f'Cannot run controlled hybrid: {error}\n')
    return 0

if __name__=='__main__':raise SystemExit(main())
