"""One fixed 20-pair linear memorization experiment; not generalization.

Pinned frozen Qwen features, an epoch-4-initialized copy of the existing affine
head, the original training objective/settings, and unchanged repository banks.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import platform
import time

import numpy as np
from safetensors.torch import save as save_tensors
import torch
from torch.nn import functional as F

from .checkpoint import load_projection_checkpoint,save_projection_checkpoint
from .dataset import FrozenQueryDataset,sha256
from .evaluate import _identity,_write,selected_checkpoint_settings
from .loss import RepositoryInfoNCELoss
from .model import ProjectionQueryEncoder
from .tokenization import QueryBatchTokenizer

MAX_EPOCHS=1000
PAIR_COUNT=20


def verify_selection(proposal,confirmations,dataset,inventory):
    """Require explicit human confirmation and exact frozen query/source identity."""
    if proposal.get('status')!='ALL_20_DIRECT_RELEVANCE_CONFIRMED' or proposal.get('human_confirmed_pairs')!=PAIR_COUNT:
        raise ValueError('All 20 target pairs must first be manually confirmed')
    pairs=proposal['pairs']
    if len(pairs)!=PAIR_COUNT or len({p['case_id'] for p in pairs})!=PAIR_COUNT:
        raise ValueError('Expected 20 distinct verified cases')
    covered=[cid for entry in confirmations for cid in entry['case_ids']]
    if len(covered)!=PAIR_COUNT or set(covered)!={p['case_id'] for p in pairs}:
        raise ValueError('Human confirmation log does not cover exactly the 20 pairs')
    if any(not entry.get('user_confirmation') or not entry.get('confirmed_at') for entry in confirmations):
        raise ValueError('Incomplete human confirmation record')
    sample_lookup={s.sample_id:s for s in dataset.samples}
    selected=[]
    for pair in pairs:
        if (pair.get('human_confirmed') is not True or pair.get('human_verification_status')!='DIRECT_RELEVANCE_CONFIRMED'
                or not pair.get('reviewer_name') or not pair.get('reviewed_at')):
            raise ValueError('A proposed pair lacks explicit human verification')
        sample=sample_lookup[pair['sample_id']]
        target=dataset.targets[sample.target_index]
        source=pair['target']
        if (sample.query!=pair['query'] or sample.query_type!=pair['query_type']
                or target.repository!=pair['repository'] or target.inventory_entry_id!=source['inventory_entry_id']
                or target.function_id!=source['function_id'] or target.base_commit!=source['base_commit']
                or target.snapshot_task_id!=source['snapshot_task_id']
                or sha256(source['source'].encode())!=source['source_sha256']
                or source['source_sha256']!=inventory[target.inventory_entry_id]['source']['source_sha256']):
            raise ValueError('Verified query/source/embedding association differs from frozen data')
        selected.append(sample)
    if len({s.target_index for s in selected})!=PAIR_COUNT:
        raise ValueError('Tiny fitting targets must be distinct')
    return selected,pairs


def preflight(checkpoint,train_bundle,verification_dir,output):
    checkpoint,train_bundle,verification_dir,output=(Path(p).absolute() for p in (checkpoint,train_bundle,verification_dir,output))
    if output.exists() or output.is_symlink():raise ValueError('Choose a fresh experiment output directory')
    if any(output.resolve().is_relative_to(p.resolve()) for p in (checkpoint.parent,train_bundle,verification_dir)):
        raise ValueError('Experiment output overlaps an immutable input')
    settings,metadata=selected_checkpoint_settings(checkpoint)
    pair_bytes=(verification_dir/'proposed_pairs.json').read_bytes()
    log_bytes=(verification_dir/'human_confirmation_log.jsonl').read_bytes()
    proposal=json.loads(pair_bytes)
    confirmations=[json.loads(line) for line in log_bytes.splitlines()]
    dataset=FrozenQueryDataset(train_bundle)
    manifest_hash=sha256((train_bundle/'manifest.json').read_bytes())
    if manifest_hash!=metadata['provenance']['training_bundle_manifest_sha256']:
        raise ValueError('Frozen training bundle differs from epoch-4 provenance')
    inventory={r['entry_id']:r for r in map(json.loads,(train_bundle/'inventory.jsonl').read_text().splitlines())}
    selected,pairs=verify_selection(proposal,confirmations,dataset,inventory)
    config={k:metadata['config'][k] for k in ('batch_size','learning_rate','weight_decay','gradient_clip_norm','temperature','seed')}
    criterion=RepositoryInfoNCELoss(torch.tensor(dataset.candidate_vectors.copy()),dataset.targets,
                                   temperature=config['temperature'])
    if any(int(criterion.candidate_mask[s.target_index].sum())<2 for s in selected):
        raise ValueError('A selected target has no eligible training negative')
    config.update(max_epochs=MAX_EPOCHS,initialization='copy_of_selected_epoch_4',
                  optimizer='AdamW',training_objective='original_repository_InfoNCE_with_direct_clone_mask',
                  primary_metrics='full_repository_bank_unmasked_exact_target',
                  stopping='fixed_1000_epochs_no_search_or_early_selection')
    settings.update(training_bundle_manifest_sha256=manifest_hash,config=config,
        verification_sha256={'proposed_pairs.json':sha256(pair_bytes),'human_confirmation_log.jsonl':sha256(log_bytes)})
    return settings,dataset,selected,pairs


def cache_features(model,batcher,samples,*,batch_size):
    """Capture the actual FP32 pooled inputs of the unchanged projection."""
    features=[];outputs=[];truncation=[]
    device=next(model.parameters()).device
    model.eval()
    handle=model.projection.register_forward_pre_hook(lambda module,inputs: features.append(inputs[0].detach().cpu().clone()))
    try:
        with torch.no_grad():
            for start in range(0,len(samples),batch_size):
                batch=batcher.encode_queries([s.query for s in samples[start:start+batch_size]])
                outputs.append(model(input_ids=batch['input_ids'].to(device),attention_mask=batch['attention_mask'].to(device)).detach().cpu())
                truncation.extend({'original_tokens':int(a),'retained_tokens':int(b),'dropped_tokens':int(c)}
                                  for a,b,c in zip(batch['original_lengths'],batch['retained_lengths'],batch['dropped_tokens']))
    finally:handle.remove()
    if len(features)!=(len(samples)+batch_size-1)//batch_size:
        raise ValueError('Projection feature capture count mismatch')
    cached=torch.cat(features).float()
    if cached.shape!=(len(samples),1024) or not bool(torch.isfinite(cached).all()):
        raise ValueError('Invalid frozen feature cache')
    # Reuse original batch shapes to check the cache reproduces the live wrapper.
    with torch.no_grad():
        restored=torch.cat([F.normalize(model.projection(cached[i:i+batch_size].to(device)),dim=1).cpu()
                            for i in range(0,len(samples),batch_size)])
    live=torch.cat(outputs)
    torch.testing.assert_close(restored,live,rtol=1e-5,atol=1e-6)
    return cached,{'cache_vs_live_output_max_abs_error':float((restored-live).abs().max()),
                   'feature_count':len(samples),'feature_dimension':1024,'truncation':truncation}


def measure(head,features,indices,dataset,criterion,*,batch_size):
    device=head.weight.device
    with torch.no_grad():
        encoded=torch.cat([F.normalize(head(features[i:i+batch_size]),dim=1) for i in range(0,len(features),batch_size)])
        # The normalized bank and query convention are exactly the training loss implementation.
        q=(encoded.double()/torch.linalg.vector_norm(encoded.double(),dim=1,keepdim=True)).float()
        full_logits=(q@criterion.candidate_vectors.T)/criterion.temperature
        repository_mask=torch.tensor([[t.repository==dataset.targets[int(target)].repository for t in dataset.targets]
                                      for target in indices.cpu().tolist()],dtype=torch.bool,device=device)
        repository_logits=full_logits.masked_fill(~repository_mask,-torch.inf)
        masked_logits=criterion.logits(encoded,indices)
        masked_loss=float(criterion(encoded,indices))
        full_loss=float(F.cross_entropy(repository_logits,indices))
        vectors=encoded.cpu().numpy().astype(np.float64)
        vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
        bank=dataset.candidate_vectors.astype(np.float64)
        bank/=np.linalg.norm(bank,axis=1,keepdims=True)
        masks=criterion.candidate_mask[indices].cpu().numpy()
        masked_scores=masked_logits.cpu().numpy()
        target_array=indices.cpu().tolist()
        ranks=[];masked_ranks=[]
        for row,positive in enumerate(target_array):
            repo=dataset.targets[positive].repository
            candidates=np.array([i for i,t in enumerate(dataset.targets) if t.repository==repo])
            cosine=bank[candidates]@vectors[row]
            ids=[dataset.targets[i].function_id for i in candidates]
            entries=[dataset.targets[i].inventory_entry_id for i in candidates]
            ordered=candidates[np.lexsort((entries,ids,-cosine))]
            ranks.append(int(np.flatnonzero(ordered==positive)[0])+1)
            allowed=np.flatnonzero(masks[row])
            ids=[dataset.targets[i].function_id for i in allowed]
            entries=[dataset.targets[i].inventory_entry_id for i in allowed]
            ordered=allowed[np.lexsort((entries,ids,-masked_scores[row,allowed]))]
            masked_ranks.append(int(np.flatnonzero(ordered==positive)[0])+1)
    if not np.isfinite([full_loss,masked_loss]).all():raise ValueError('Nonfinite fixed-weight loss')
    def metrics(values):
        return {'hit_at_1':sum(r==1 for r in values)/len(values),
                'hit_at_5':sum(r<=5 for r in values)/len(values),
                'mrr':sum(1/r for r in values)/len(values),'ranks':values}
    return {'full_bank_loss':full_loss,'training_mask_loss':masked_loss,
            'unmasked':metrics(ranks),'training_masked':metrics(masked_ranks)}


def fit_projection(model,features,samples,dataset,config,*,on_epoch=None):
    """Train only the existing head on fixed features; no Qwen forward calls."""
    device=model.projection.weight.device
    features=features.detach().to(device=device,dtype=torch.float32)
    if features.shape!=(len(samples),1024) or not bool(torch.isfinite(features).all()):
        raise ValueError('Invalid tiny fitting features')
    indices=torch.tensor([s.target_index for s in samples],device=device,dtype=torch.int64)
    criterion=RepositoryInfoNCELoss(torch.tensor(dataset.candidate_vectors.copy()),dataset.targets,
                                  temperature=config['temperature']).to(device)
    model.encoder.requires_grad_(False)
    model.encoder.eval()
    model.projection.requires_grad_(True)
    optimizer=torch.optim.AdamW(model.projection.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    generator=torch.Generator(device='cpu').manual_seed(config['seed'])
    history=[]
    for epoch in range(config['max_epochs']+1):
        online_loss=0.0
        if epoch:
            order=torch.randperm(len(samples),generator=generator).tolist()
            for start in range(0,len(order),config['batch_size']):
                chosen=torch.tensor(order[start:start+config['batch_size']],device=device)
                optimizer.zero_grad(set_to_none=True)
                projected=F.normalize(model.projection(features[chosen]),dim=1)
                loss=criterion(projected,indices[chosen])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.projection.parameters(),config['gradient_clip_norm'],error_if_nonfinite=True)
                optimizer.step()
                online_loss+=float(loss.detach())*len(chosen)
        metrics=measure(model.projection,features,indices,dataset,criterion,batch_size=config['batch_size'])
        row={'epoch':epoch,'online_training_mask_loss':online_loss/len(samples) if epoch else None,**metrics}
        history.append(row)
        if on_epoch:on_epoch(row)
    return history


def report(history):
    first,last=history[0],history[-1]
    reached=[r['epoch'] for r in history if all(rank==1 for rank in r['unmasked']['ranks'])]
    return {'query_count':len(last['unmasked']['ranks']),'epochs_completed':last['epoch'],
        'initial':first,'final':last,'ever_full_bank_20_of_20':bool(reached),
        'first_full_bank_perfect_epoch':reached[0] if reached else None,
        'final_full_bank_all_correct':all(rank==1 for rank in last['unmasked']['ranks']),
        'interpretation':('The existing affine head can fit these same verified training queries against the full repository banks.'
                          if reached else 'This fixed run did not achieve perfect full-bank retrieval within its budget; this does not prove the affine head cannot memorize the pairs.'),
        'limit':'Training-fit experiment only; no claim of generalization, repair success, or need for LoRA.'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--train-bundle',required=True,type=Path)
    parser.add_argument('--verification-dir',required=True,type=Path)
    parser.add_argument('--output-dir',required=True,type=Path)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    try:
        settings,dataset,samples,pairs=preflight(args.checkpoint,args.train_bundle,args.verification_dir,args.output_dir)
        config=settings['config']
        if args.dry_run:
            print(json.dumps({'mode':'dry_run','verified_pairs':len(samples),'distinct_targets':len({s.target_index for s in samples}),
                'full_candidate_functions':len(dataset.targets),'settings':settings,
                'qwen_loaded':False,'training_started':False,'output_created':False},indent=2))
            return 0
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise ValueError('BF16 CUDA GPU required')
        torch.manual_seed(config['seed']);torch.cuda.manual_seed_all(config['seed'])
        started=time.perf_counter()
        batcher=QueryBatchTokenizer.from_pretrained(revision=settings['revision'],instruction=settings['instruction'],
                    max_length=settings['max_length'],local_files_only=True)
        model=ProjectionQueryEncoder.from_pretrained(revision=settings['revision'],device='cuda',dtype=torch.bfloat16,local_files_only=True)
        load_projection_checkpoint(args.checkpoint,model)
        if _identity(args.checkpoint)!=settings['checkpoint_files_sha256']:raise ValueError('Original checkpoint changed')
        encoder_before=[(p,p._version,p.data_ptr()) for p in model.encoder.parameters()]
        encoder_calls=[0]
        hook=model.encoder.register_forward_hook(lambda *_:encoder_calls.__setitem__(0,encoder_calls[0]+1))
        features,cache_checks=cache_features(model,batcher,samples,batch_size=settings['batch_size'])
        calls_for_cache=encoder_calls[0]
        load_seconds=time.perf_counter()-started
        output=args.output_dir.absolute();output.parent.mkdir(parents=True,exist_ok=True);output.mkdir()
        _write(output/'run.json',{'schema_version':1,'role':'20_pair_training_fit_not_generalization','settings':settings,
            'sample_ids':[s.sample_id for s in samples], 'case_ids':[p['case_id'] for p in pairs],
            'candidate_counts_by_repository':{repo:sum(t.repository==repo for t in dataset.targets) for repo in sorted({t.repository for t in dataset.targets})},
            'model_load_and_feature_cache_seconds':load_seconds,'cache_verification':cache_checks,
            'runtime':{'python':platform.python_version(),'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name()},
            'created_at':datetime.now(timezone.utc).isoformat()})
        weights=save_tensors({'pooled_features':features.contiguous()})
        with (output/'features.safetensors').open('xb') as handle:handle.write(weights)
        _write(output/'features_manifest.json',{'sha256':sha256(weights),'sample_ids':[s.sample_id for s in samples],
                    'shape':list(features.shape),'dtype':'float32','frozen_backbone_revision':settings['revision']})
        with (output/'epochs.jsonl').open('x') as trace:
            def logged(row):
                trace.write(json.dumps(row,allow_nan=False)+'\n');trace.flush()
                if row['epoch']%25==0 or row['epoch']==1:
                    print(f"epoch {row['epoch']}/{MAX_EPOCHS}: full_loss={row['full_bank_loss']:.6f}; full_Hit@1={row['unmasked']['hit_at_1']:.2%}; masked_Hit@1={row['training_masked']['hit_at_1']:.2%}",flush=True)
            history=fit_projection(model,features,samples,dataset,config,on_epoch=logged)
        hook.remove()
        if encoder_calls[0]!=calls_for_cache:raise ValueError('Backbone was called during cached-head training')
        if any(p._version!=v or p.data_ptr()!=pointer for p,v,pointer in encoder_before):raise ValueError('Frozen backbone changed')
        if any(p.grad is not None for p in model.encoder.parameters()):raise ValueError('Frozen backbone received gradients')
        if _identity(args.checkpoint)!=settings['checkpoint_files_sha256']:raise ValueError('Original checkpoint files changed')
        if sha256((args.train_bundle/'manifest.json').read_bytes())!=settings['training_bundle_manifest_sha256']:
            raise ValueError('Original training manifest changed')
        FrozenQueryDataset(args.train_bundle)
        for name,digest in settings['verification_sha256'].items():
            if sha256((args.verification_dir/name).read_bytes())!=digest:raise ValueError('Verification inputs changed')
        save_projection_checkpoint(output/'fitted_projection',model,metadata={'experiment_role':'20_pair_memorization_only',
            'epoch':history[-1]['epoch'],'initial_checkpoint_sha256':settings['checkpoint_files_sha256'],
            'sample_ids':[s.sample_id for s in samples],'config':config,'final_training_metrics':history[-1]})
        with (output/'curves.csv').open('x',newline='') as handle:
            writer=csv.writer(handle);writer.writerow(['epoch','full_bank_loss','training_mask_loss','full_hit_at_1','full_hit_at_5','full_mrr','masked_hit_at_1'])
            for row in history:writer.writerow([row['epoch'],row['full_bank_loss'],row['training_mask_loss'],row['unmasked']['hit_at_1'],row['unmasked']['hit_at_5'],row['unmasked']['mrr'],row['training_masked']['hit_at_1']])
        result=report(history)
        _write(output/'verification.json',{'original_checkpoint_unchanged':True,'training_payloads_reverified':True,
            'human_verification_inputs_unchanged':True,'frozen_backbone_unchanged':True,'no_backbone_gradients':True,
            'backbone_forward_calls_for_cache':calls_for_cache,'backbone_forward_calls_during_fit':0,**cache_checks})
        text=['# Twenty-pair linear fitting experiment','',result['interpretation'],'',
             f"Epochs: {result['epochs_completed']}. First full-bank perfect epoch: {result['first_full_bank_perfect_epoch']}.",'',
             '| Measurement | Before fitting | Final |','|---|---:|---:|',
             f"| Full repository-bank loss | {history[0]['full_bank_loss']:.6f} | {history[-1]['full_bank_loss']:.6f} |",
             f"| Full-bank exact Hit@1 | {history[0]['unmasked']['hit_at_1']:.2%} | {history[-1]['unmasked']['hit_at_1']:.2%} |",
             f"| Full-bank exact Hit@5 | {history[0]['unmasked']['hit_at_5']:.2%} | {history[-1]['unmasked']['hit_at_5']:.2%} |",
             f"| Full-bank MRR | {history[0]['unmasked']['mrr']:.6f} | {history[-1]['unmasked']['mrr']:.6f} |",'',
             'Training updates used the original repository/clone-masked InfoNCE. Full-bank loss and retrieval retain every same-repository candidate, including clone competitors. Primary ranks use normalized float64 cosine and the original deterministic ID tie-breaking.', '',
             'The head starts from a copy of epoch 4. Qwen features are cached once without changing pooling or instruction settings. Only this new head is trained. The same 20 queries are measured; there are no validation or final held-out queries in this experiment.', '',
             'Human confirmations establish direct relevance, not exhaustive uniqueness. Fitting these queries does not demonstrate generalization; failure within this fixed budget does not prove the architecture is incapable or that LoRA is required. Curves are stored in epochs.jsonl and curves.csv.', '']
        with (output/'report.md').open('x') as handle:handle.write('\n'.join(text))
        _write(output/'summary.json',{'schema_version':1,'status':'complete',**result,'finished_at':datetime.now(timezone.utc).isoformat()})
        print(json.dumps(result,indent=2),flush=True);print(f'Saved small fitting experiment: {output}',flush=True)
    except (OSError,ValueError,RuntimeError,KeyError,TypeError,AssertionError) as error:
        parser.exit(1,f'Cannot run small fit: {error}\n')
    return 0


if __name__=='__main__':raise SystemExit(main())
