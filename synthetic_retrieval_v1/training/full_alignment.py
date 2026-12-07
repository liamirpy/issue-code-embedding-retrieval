"""One controlled full-data alignment experiment; no final-test partitions are loaded."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from types import SimpleNamespace
from .checkpoint import load_projection_checkpoint, save_projection_checkpoint
from .dataset import FrozenQueryDataset, sha256
from .diagnose_training import score_training_retrieval
from .evaluate import selected_checkpoint_settings, _identity
from .model import ProjectionQueryEncoder
from .tokenization import QueryBatchTokenizer
from .trainer import TrainConfig, preflight_training_inputs, _validate, _write_json, _append
from .validation import load_validation_bundle


def head_from_checkpoint(path, revision):
    encoder=torch.nn.Module()
    encoder.config=SimpleNamespace(hidden_size=1024,model_type='qwen3')
    with torch.random.fork_rng(devices=[]):
        model=ProjectionQueryEncoder(encoder,revision=revision)
    metadata=load_projection_checkpoint(path,model)
    return model.projection,metadata


def verify_batch_order(actual_ids, expected_ids):
    """Compare ordered IDs independently of tuple/list serialization."""
    if list(actual_ids) != list(expected_ids):
        raise ValueError('Batch order differs from original InfoNCE')


def alignment_loss(predicted, targets):
    return (1-(F.normalize(predicted,dim=-1)*F.normalize(targets,dim=-1)).sum(dim=-1)).mean()


def select_best(best_score, score):
    return best_score is None or score > best_score


def margins(rows):
    values=np.array([r['target_minus_best_competitor_margin'] for r in rows])
    ranks=[r['target_rank'] for r in rows]
    return {'query_count':len(rows),'median_target_rank':float(np.median(ranks)),
        'margin_quantiles':dict(zip(('min','p05','p25','median','p75','p95','max'),map(float,np.quantile(values,[0,.05,.25,.5,.75,.95,1])))),
        'narrow_correct_counts':{str(t):sum(r['target_rank']==1 and 0<r['target_minus_best_competitor_margin']<=t for r in rows) for t in (1e-6,1e-5,1e-4)},
        'zero_margin_rank1_count':sum(r['target_rank']==1 and r['target_minus_best_competitor_margin']==0 for r in rows)}


def stability(previous, current):
    if previous is None:return None
    if [r['sample_id'] for r in previous]!=[r['sample_id'] for r in current]:
        raise ValueError('Cross-epoch row identities changed')
    counts={'target_rank_changed':0,'top1_changed':0,'rank1_correctness_changed':0}
    for a,b in zip(previous,current):
        counts['target_rank_changed']+=a['target_rank']!=b['target_rank']
        counts['top1_changed']+=a['top_inventory_entry_ids'][0]!=b['top_inventory_entry_ids'][0]
        counts['rank1_correctness_changed']+=(a['target_rank']==1)!=(b['target_rank']==1)
    return {'query_count':len(current),**counts,
        'rates':{k:v/len(current) for k,v in counts.items()}}


def preflight(original, train_bundle, validation_bundle, output):
    original=Path(original);output=Path(output)
    settings,selected=selected_checkpoint_settings(original/'epoch_0004')
    initial,metadata=head_from_checkpoint(original/'epoch_0000',settings['revision'])
    if metadata.get('epoch')!=0 or metadata.get('global_steps')!=0:
        raise ValueError('An exact saved untrained epoch-zero checkpoint is required')
    if metadata['provenance']!=selected['provenance'] or metadata['config']!=selected['config']:
        raise ValueError('Epoch-zero and selected InfoNCE run provenance differ')
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(original.resolve()):
        raise ValueError('Choose a fresh output directory outside original run')
    config=TrainConfig(**metadata['config']);config.validate()
    fixed={'epochs':10,'batch_size':8,'learning_rate':.001,'weight_decay':.0001,'gradient_clip_norm':1.,'seed':42}
    if any(getattr(config,k)!=v for k,v in fixed.items()):raise ValueError('Baseline config differs from prescribed trial')
    d=FrozenQueryDataset(train_bundle);v=load_validation_bundle(validation_bundle)
    d,training_sha,_=preflight_training_inputs(d,v,output,config=config)
    if (len(d),len(d.targets),len({s.target_index for s in d.samples}),len(v.tasks))!=(1165,782,642,16):
        raise ValueError('Frozen input counts differ from prescribed experiment')
    if Counter(s.query_type for s in d.samples)!=Counter(functional=553,edge_case=191,hypothetical_troubleshooting=421):
        raise ValueError('Query-type counts differ')
    if Counter(t.repository for t in v.tasks)!=Counter({'fastapi/fastapi':13,'psf/requests':3}):raise ValueError('Wrong validation membership')
    prov=selected['provenance']
    if (training_sha!=prov['training_bundle_manifest_sha256'] or v.manifest_sha256!=prov['validation_bundle_manifest_sha256'] or v.split_sha256!=prov['validation_split_sha256']):
        raise ValueError('Baseline and alignment input hashes differ')
    trace=[json.loads(x) for x in (original/'steps.jsonl').read_text().splitlines()]
    if len(trace)!=1460:raise ValueError('Missing full baseline batch-order trace')
    expected={s.sample_id for s in d.samples}
    for epoch in range(1,11):
        batches=[r for r in trace if r['epoch']==epoch]
        ids=[sid for r in batches for sid in r['sample_ids']]
        if len(batches)!=146 or len(ids)!=1165 or set(ids)!=expected:raise ValueError('Invalid baseline epoch order')
    paths=[original/'steps.jsonl',original/'epochs.jsonl',original/'summary.json',original/'best.json',Path(train_bundle)/'manifest.json',Path(validation_bundle)/'manifest.json']
    paths += [original/name/file for name in ('epoch_0000','epoch_0004') for file in ('manifest.json','projection.safetensors')]
    hashes={str(p.resolve()):sha256(p.read_bytes()) for p in paths}
    return settings,selected,metadata,config,d,v,trace,hashes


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
    targets=torch.tensor(d.candidate_vectors.copy(),device=device)
    out=args.output_dir;out.parent.mkdir(parents=True,exist_ok=True);out.mkdir()
    provenance={**initial_meta['provenance'],'objective':'cosine_alignment','original_run_input_sha256':hashes,
        'initial_checkpoint_sha256':_identity(args.original_run/'epoch_0000'),
        'cache_policy':'No complete verified feature cache supplied. Preserve live original minibatch contexts; 20-example cache has different batching and is not substituted.',
        'source_sha256':{name:sha256((Path(__file__).parent/name).read_bytes()) for name in ('full_alignment.py','diagnose_training.py','validation.py','model.py','tokenization.py')}}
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
            weighted=0.;seen=0
            if epoch:
                model.train()
                expected=[r for r in trace if r['epoch']==epoch]
                for number,batch in enumerate(loader):
                    verify_batch_order(batch['sample_ids'],expected[number]['sample_ids'])
                    optimizer.zero_grad(set_to_none=True)
                    predicted=model(input_ids=batch['input_ids'].to(device),attention_mask=batch['attention_mask'].to(device))
                    loss=alignment_loss(predicted,targets[batch['target_indices'].to(device)])
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(list(model.trainable_parameters()),1.,error_if_nonfinite=True)
                    optimizer.step();steps+=1
                    if any(not torch.isfinite(p).all() for p in model.projection.parameters()):raise ValueError('Nonfinite projection')
                    count=len(batch['sample_ids']);weighted+=float(loss.detach())*count;seen+=count
                    _append(out/'steps.jsonl',{'epoch':epoch,'step':number+1,'global_step':steps,'sample_ids':batch['sample_ids'],'loss':float(loss.detach()),'gradient_norm_before_clip':float(norm)})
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
            checkpoint=f'epoch_{epoch:04d}'
            save_projection_checkpoint(out/checkpoint,model,metadata={'epoch':epoch,'global_steps':steps,'config':asdict(config),'provenance':provenance,'validation':val,'train_loss':weighted/seen if seen else None})
            _write_json(out/f'training_epoch_{epoch:04d}.json',training)
            _write_json(out/f'validation_epoch_{epoch:04d}.json',val)
            row={'epoch':epoch,'global_steps':steps,'train_loss':weighted/seen if seen else None,'synthetic':{k:w for k,w in training.items() if k!='per_query'},'validation':{k:w for k,w in val.items() if k!='per_task'},'stability':change}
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
                    'cosine_alignment':{'selected_epoch':best_epoch,'own_online_training_loss':epoch_rows[best_epoch]['train_loss'],'training':chosen['overall'],'validation':{k:chosen_val[k] for k in ('mrr_all','mrr_covered','hit_at_k')}}}
        _write_json(out/'comparison.json',comparison)
        summary={'status':'complete','epochs_completed':10,'global_steps':steps,'best_epoch':best_epoch,'best_score':best_score,'best_checkpoint':f'epoch_{best_epoch:04d}','selection_metric':'mrr_all','wall_seconds':time.perf_counter()-start,'original_inputs_unchanged':True}
        _write_json(out/'summary.json',summary)
        _write_json(out/'run.json',{'status':'complete','config':asdict(config),'provenance':provenance})
        make_report(out,comparison,epoch_rows)
    except BaseException as error:
        _write_json(out/'run.json',{'status':'failed','error':str(error),'global_steps':steps,'config':asdict(config),'provenance':provenance})
        raise
    print(f'Saved controlled experiment: {out}',flush=True)


def make_report(out,comparison,epochs):
    a,b=comparison['original_infonce'],comparison['cosine_alignment']
    lines=['# Full synthetic cosine alignment versus InfoNCE','','Selected by development-validation MRR across all 16 issues; strict improvements only, earliest tie including epoch zero. No familiar or Rich evaluation was loaded.','',
        '| Metric | Original InfoNCE | Cosine alignment |','|---|---:|---:|',f'| Selected epoch | 4 | {b["selected_epoch"]} |']
    for key in ('1','5','10'):lines.append(f'| Synthetic Hit@{key} | {a["training"]["hit_at_k"][key]:.6f} | {b["training"]["hit_at_k"][key]:.6f} |')
    for label,key in [('Synthetic MRR','mrr'),('Synthetic median target rank','median_target_rank')]:
        av=a['training'].get(key);bv=b['training'][key]
        if av is None:
            original=json.loads((out/'infonce_selected_training.json').read_text());av=float(np.median([r['target_rank'] for r in original['per_query']]))
        lines.append(f'| {label} | {av:.6f} | {bv:.6f} |')
    for key in ('mrr_all','mrr_covered'):lines.append(f'| Validation {key} | {a["validation"][key]:.6f} | {b["validation"][key]:.6f} |')
    for key in ('1','5','10'):lines.append(f'| Validation Hit@{key} | {a["validation"]["hit_at_k"][key]:.6f} | {b["validation"]["hit_at_k"][key]:.6f} |')
    lines.append(f'| Own online training loss (different objectives) | {a["own_online_training_loss"]} | {b["own_online_training_loss"]} |')
    train_gain=b['training']['mrr']>a['training']['mrr'];val_gain=b['validation']['mrr_all']>a['validation']['mrr_all']
    interpretation=('Both synthetic MRR and development MRR increased: alignment is promising in this controlled comparison.' if train_gain and val_gain else 'Synthetic MRR increased without a development-MRR increase: inspect synthetic-to-real transfer and overfitting.' if train_gain else 'Synthetic MRR did not improve; inspect per-type behavior, code geometry and generalization before changing capacity.')
    lines+=['','## Interpretation','',interpretation,'','This is one fixed-seed comparison. The development set has only 16 issues, with three related Requests cases. Selection among 11 checkpoints can amplify noise; small score changes do not establish generalization. Epoch-zero is eligible under the original rule. Raw losses optimize different quantities and cannot be compared as model quality.','',
        'Full per-type/repository metrics and signed-margin quantiles are in training_epoch_XXXX.json. Narrow correct margins use descriptive thresholds 1e-6, 1e-5 and 1e-4; these are not training margins or selection criteria. Epoch logs report target-rank changes, top-1 changes and rank-1-correctness changes separately.','',
        'No complete verified feature cache was available. Training retains the original live BF16 Qwen minibatch contexts and verifies all 1,460 sample-ID batches against the original run. Evaluation uses the unchanged shared scoring routines and the same preprocessing. This avoids substituting the differently batched 20-example cache. The encoder stays frozen.','',
        'The familiar and Rich groups were previously examined and informed this research direction; they are not untouched test sets. They were neither evaluated nor used for selection here. No further training is launched.','',
        '## Per-epoch stability','','| Epoch | Synthetic MRR | Validation MRR | Target ranks changed | Top-1 changed |','|---|---:|---:|---:|---:|']
    for e in epochs:
        st=e['stability'] or {};lines.append(f'| {e["epoch"]} | {e["synthetic"]["overall"]["mrr"]:.6f} | {e["validation"]["mrr_all"]:.6f} | {st.get("target_rank_changed","—")} | {st.get("top1_changed","—")} |')
    baseline_epochs=json.loads((out/'infonce_epochs.json').read_text())
    lines+=['','## Separate objective-specific learning curves','','| Epoch | InfoNCE online loss | Alignment online loss |','|---|---:|---:|']
    for original,current in zip(baseline_epochs,epochs):
        lines.append(f'| {current["epoch"]} | {original["train_loss"]} | {current["train_loss"]} |')
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('original-run','train-bundle','validation-bundle','output-dir'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--dry-run',action='store_true');args=parser.parse_args(argv)
    try:
        ready=preflight(args.original_run,args.train_bundle,args.validation_bundle,args.output_dir)
        if args.dry_run:
            print(json.dumps({'mode':'dry_run','training_queries':len(ready[4]),'candidate_functions':len(ready[4].targets),'query_types':dict(Counter(s.query_type for s in ready[4].samples)),'validation_tasks':len(ready[5].tasks),'initialization':'exact original epoch_0000 restored','config':asdict(ready[3]),'input_sha256':ready[7],'qwen_loaded':False,'output_created':False},indent=2));return 0
        train(args,ready)
    except (ValueError,OSError,RuntimeError) as error:parser.exit(1,f'Cannot run controlled alignment: {error}\n')
    return 0

if __name__=='__main__':raise SystemExit(main())
