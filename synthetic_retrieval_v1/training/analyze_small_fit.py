"""CPU-only affine-capacity diagnosis using existing cached features; no fitting loop."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from safetensors.torch import load as load_tensors
import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import load_projection_checkpoint
from .dataset import sha256
from .evaluate import _identity,_write
from .loss import RepositoryInfoNCELoss
from .model import ProjectionQueryEncoder
from .small_fit import preflight


def spectrum(matrix):
    values=np.linalg.svd(np.asarray(matrix,dtype=np.float64),compute_uv=False)
    tol64=max(matrix.shape)*np.finfo(np.float64).eps*values[0]
    tol32=max(matrix.shape)*np.finfo(np.float32).eps*values[0]
    return {'shape':list(matrix.shape),'singular_values':values.tolist(),
        'rank_float64':int((values>tol64).sum()),'tolerance_float64':float(tol64),
        'rank_at_float32_tolerance':int((values>tol32).sum()),'tolerance_float32':float(tol32),
        'condition_number':float(values[0]/values[-1]) if values[-1]>0 else None}


def unit(matrix):
    matrix=np.asarray(matrix,dtype=np.float64)
    norms=np.linalg.norm(matrix,axis=1,keepdims=True)
    if not np.isfinite(matrix).all() or not np.isfinite(norms).all() or not (norms>0).all():
        raise ValueError('Nonfinite or zero vector')
    return matrix/norms


def affine_solution(features,targets):
    design=np.column_stack((features.astype(np.float64),np.ones(len(features))))
    coefficients,residuals,rank,values=np.linalg.lstsq(design,targets.astype(np.float64),rcond=None)
    reconstructed=design@coefficients
    error=reconstructed-targets
    return coefficients,reconstructed,{'design':spectrum(design),'lstsq_rank':int(rank),
        'reconstruction_frobenius_error':float(np.linalg.norm(error)),
        'reconstruction_relative_error':float(np.linalg.norm(error)/np.linalg.norm(targets)),
        'reconstruction_max_abs_error':float(np.max(np.abs(error))),
        'weight_frobenius_norm':float(np.linalg.norm(coefficients[:-1])),
        'bias_l2_norm':float(np.linalg.norm(coefficients[-1])),
        'max_abs_coefficient':float(np.max(np.abs(coefficients)))}


def head_from_checkpoint(path,revision):
    encoder=nn.Module();encoder.config=SimpleNamespace(hidden_size=1024,model_type='qwen3')
    with torch.random.fork_rng(devices=[]):model=ProjectionQueryEncoder(encoder,revision=revision)
    metadata=load_projection_checkpoint(path,model)
    raw=load_tensors((Path(path)/'projection.safetensors').read_bytes())
    for name,value in model.projection.state_dict().items():
        if not torch.equal(value,raw['projection.'+name]):raise ValueError('Checkpoint restoration mismatch')
    return model.projection,metadata


def project32(head,features,batch_size):
    with torch.no_grad():
        return torch.cat([F.normalize(head(features[i:i+batch_size]),dim=1)
                          for i in range(0,len(features),batch_size)]).numpy()


def evaluate(outputs,samples,dataset,criterion,pairs):
    queries=unit(outputs);bank=unit(dataset.candidate_vectors)
    rows=[]
    for query,sample,pair in zip(queries,samples,pairs):
        positive=sample.target_index;target=dataset.targets[positive]
        candidates=np.array([i for i,t in enumerate(dataset.targets) if t.repository==target.repository])
        scores=bank[candidates]@query
        ids=[dataset.targets[i].function_id for i in candidates]
        entries=[dataset.targets[i].inventory_entry_id for i in candidates]
        order=np.lexsort((entries,ids,-scores));ranked=candidates[order]
        rank=int(np.flatnonzero(ranked==positive)[0])+1
        competitor=int(next(i for i in ranked if i!=positive))
        target_score=float(bank[positive]@query);competitor_score=float(bank[competitor]@query)
        rows.append({'case_id':pair['case_id'],'sample_id':sample.sample_id,'query':sample.query,
            'repository':target.repository,'target_inventory_entry_id':target.inventory_entry_id,
            'target_function_id':target.function_id,'target_rank':rank,'target_score':target_score,
            'top_inventory_entry_id':dataset.targets[int(ranked[0])].inventory_entry_id,
            'top_function_id':dataset.targets[int(ranked[0])].function_id,'top_score':float(scores[order[0]]),
            'competitor_inventory_entry_id':dataset.targets[competitor].inventory_entry_id,
            'competitor_function_id':dataset.targets[competitor].function_id,'competitor_score':competitor_score,
            'target_minus_best_competitor_margin':target_score-competitor_score,
            'candidate_count':len(candidates)})
    # Actual training mask and temperature; arbitrary prediction precision is
    # normalized in float64 and then scored in float32 just as the original loss.
    indices=torch.tensor([s.target_index for s in samples])
    values=torch.tensor(np.asarray(outputs).copy())
    with torch.no_grad():
        masked_loss=float(criterion(values,indices))
        q=torch.tensor(queries,dtype=torch.float32)
        logits=(q@criterion.candidate_vectors.T)/criterion.temperature
        repo_mask=torch.tensor([[t.repository==dataset.targets[int(i)].repository for t in dataset.targets] for i in indices])
        full_loss=float(F.cross_entropy(logits.masked_fill(~repo_mask,-torch.inf),indices))
    return {'hit_at_1':sum(r['target_rank']==1 for r in rows)/len(rows),
        'hit_at_5':sum(r['target_rank']<=5 for r in rows)/len(rows),
        'mrr':sum(1/r['target_rank'] for r in rows)/len(rows),
        'ranks':[r['target_rank'] for r in rows],'original_mask_infonce':masked_loss,
        'full_repository_infonce':full_loss,
        'min_target_competitor_margin':min(r['target_minus_best_competitor_margin'] for r in rows),
        'per_query':rows}


def unit_ball_certificate(outputs,samples,dataset,criterion,pairs):
    """Convex tangent lower bounds; no numerical optimizer or training updates.

    Reference loss uses float64, exactly unit code/query vectors, the original
    candidate masks and temperature. It excludes weight decay. The lower bound
    for correct ranking imposes just one necessary competitor half-space.
    """
    queries=unit(outputs);bank=unit(dataset.candidate_vectors);temperature=criterion.temperature
    masks=criterion.candidate_mask.cpu().numpy();rows=[]
    for q,sample,pair in zip(queries,samples,pairs):
        positive=sample.target_index;allowed=bank[masks[positive]]
        logits=allowed@q/temperature;maximum=logits.max();ex=np.exp(logits-maximum)
        probabilities=ex/ex.sum()
        loss=float(maximum+np.log(ex.sum())-bank[positive]@q/temperature)
        gradient=(probabilities@allowed-bank[positive])/temperature
        radial=float(gradient@q);norm=float(np.linalg.norm(gradient))
        gap=max(0.,radial+norm)
        candidates=[i for i,t in enumerate(dataset.targets) if t.repository==dataset.targets[positive].repository and i!=positive]
        competitor=min(candidates,key=lambda i:(-float(bank[i]@q),dataset.targets[i].function_id,dataset.targets[i].inventory_entry_id))
        delta=bank[positive]-bank[competitor];length=float(np.linalg.norm(delta))
        strictly_wrong=bool(delta@q<0)
        if length:
            v=delta/length;parallel=float(gradient@v)
            support=-norm if parallel<=0 else -float(np.linalg.norm(gradient-parallel*v))
        else:support=-norm
        corrected_lower_bound=float(loss-radial+support)
        rows.append({'case_id':pair['case_id'],'reference_loss':loss,'unit_ball_loss_lower_bound':loss-gap,
            'suboptimality_upper_bound':gap,'tangent_gradient_norm':float(np.linalg.norm(gradient-radial*q)),
            'strictly_wrong_top_competitor':strictly_wrong,'competitor_function_id':dataset.targets[competitor].function_id,
            'correct_vs_this_competitor_loss_lower_bound':corrected_lower_bound,
            'required_loss_increase_lower_bound':corrected_lower_bound-loss,
            'perfect_ranking_necessary_loss_lower_bound':corrected_lower_bound if strictly_wrong else loss-gap})
    reference=np.asarray(criterion.candidate_vectors.cpu(),dtype=np.float64)
    bank_error=float(np.linalg.norm(reference-bank,axis=1).max())
    return {'reference':'Float64 unit-vector InfoNCE data loss; original masks/temperature; no weight decay term',
        'per_query':rows,'mean_reference_loss':float(np.mean([r['reference_loss'] for r in rows])),
        'mean_unit_ball_loss_lower_bound':float(np.mean([r['unit_ball_loss_lower_bound'] for r in rows])),
        'mean_suboptimality_upper_bound':float(np.mean([r['suboptimality_upper_bound'] for r in rows])),
        'max_query_suboptimality_upper_bound':max(r['suboptimality_upper_bound'] for r in rows),
        'perfect_all_queries_loss_lower_bound':float(np.mean([r['perfect_ranking_necessary_loss_lower_bound'] for r in rows])),
        'strictly_wrong_queries_with_positive_correction_penalty':sum(r['strictly_wrong_top_competitor'] and r['required_loss_increase_lower_bound']>0 for r in rows),
        'uniform_real_arithmetic_loss_error_bound_from_float32_bank_norms':2*bank_error/temperature,
        'numeric_scope':'Bounds concern the mathematical float64 reference. The last bound covers bank-normalization rounding, not every hardware arithmetic error.'}


def curve_analysis(history,config):
    if [r['epoch'] for r in history]!=list(range(config['max_epochs']+1)):
        raise ValueError('Incomplete/duplicate epoch trace')
    windows=[]
    for start,end in ((0,100),(100,500),(500,900),(900,1000)):
        subset=[r for r in history if start<=r['epoch']<=end]
        if not subset:continue
        loss=np.array([r['full_bank_loss'] for r in subset]);hits=[r['unmasked']['hit_at_1'] for r in subset]
        windows.append({'start_epoch':start,'end_epoch':end,'loss_start':float(loss[0]),'loss_end':float(loss[-1]),
            'loss_change':float(loss[-1]-loss[0]),'loss_min':float(loss.min()),'loss_max':float(loss.max()),
            'hit1_min':min(hits),'hit1_max':max(hits),'hit1_transitions':sum(a!=b for a,b in zip(hits,hits[1:]))})
    hits=[r['unmasked']['hit_at_1'] for r in history]
    return {'epochs_logged':len(history),'epochs_completed':history[-1]['epoch'],'windows':windows,
        'hit1_transitions_total':sum(a!=b for a,b in zip(hits,hits[1:])),
        'best_hit1':max(hits),'first_best_hit1_epoch':next(r['epoch'] for r in history if r['unmasked']['hit_at_1']==max(hits)),
        'optimizer_steps_inferred_from_loop':history[-1]['epoch']*((20+config['batch_size']-1)//config['batch_size']),
        'optimizer_steps_independently_logged':False,
        'historical_gradient_norms':'not logged; cannot reconstruct historical magnitudes or prove every gradient was nonzero',
        'finite_gradient_guard':'current source uses clip_grad_norm_(error_if_nonfinite=True); completion is consistent with no guard failure, not a historical gradient trace'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True,type=Path)
    parser.add_argument('--original-checkpoint',required=True,type=Path)
    parser.add_argument('--train-bundle',required=True,type=Path)
    parser.add_argument('--verification-dir',required=True,type=Path)
    parser.add_argument('--output-dir',required=True,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    run=args.run_dir
    source_paths=[p for p in run.rglob('*') if p.is_file()]
    source_paths.extend(args.original_checkpoint/name for name in ('manifest.json','projection.safetensors'))
    source_paths.extend(args.verification_dir/name for name in ('proposed_pairs.json','human_confirmation_log.jsonl'))
    hashes={str(p):sha256(p.read_bytes()) for p in source_paths}
    settings,dataset,samples,pairs=preflight(args.original_checkpoint,args.train_bundle,args.verification_dir,args.output_dir)
    recorded=json.loads((run/'run.json').read_text());summary=json.loads((run/'summary.json').read_text())
    manifest=json.loads((run/'features_manifest.json').read_text());verification=json.loads((run/'verification.json').read_text())
    ids=[s.sample_id for s in samples]
    if (recorded['settings']!=settings or recorded['sample_ids']!=ids or manifest['sample_ids']!=ids
            or manifest['frozen_backbone_revision']!=settings['revision'] or summary['status']!='complete'):
        raise ValueError('Run settings or feature row identities differ')
    blob=(run/'features.safetensors').read_bytes()
    if sha256(blob)!=manifest['sha256']:raise ValueError('Feature cache hash mismatch')
    cache=load_tensors(blob)
    if set(cache)!={'pooled_features'}:raise ValueError('Unexpected cached tensors')
    features=cache['pooled_features']
    if features.shape!=(20,1024) or features.dtype!=torch.float32 or manifest['shape']!=[20,1024]:
        raise ValueError('Feature shape/dtype mismatch')
    X=features.numpy().astype(np.float64)
    if not np.isfinite(X).all():raise ValueError('Nonfinite frozen features')
    normalized=unit(X);cosine=normalized@normalized.T;off=cosine[np.triu_indices(20,1)]
    geometry={'shape':list(X.shape),'nan_count':int(np.isnan(X).sum()),'inf_count':int(np.isinf(X).sum()),
        'feature_norms':np.linalg.norm(X,axis=1).tolist(),
        'duplicate_row_pairs':[[i,j] for i in range(20) for j in range(i+1,20) if np.array_equal(X[i],X[j])],
        'pairwise_cosine_off_diagonal':{'min':float(off.min()),'median':float(np.median(off)),'max':float(off.max())},
        'raw_features':spectrum(X),'augmented_features':spectrum(np.column_stack((X,np.ones(20)))),
        'row_normalized_features':spectrum(normalized),'centered_features':spectrum(X-X.mean(axis=0))}
    Y=dataset.candidate_vectors[[s.target_index for s in samples]].astype(np.float64)
    theta,ls_outputs,least_squares=affine_solution(X,Y)
    criterion=RepositoryInfoNCELoss(torch.tensor(dataset.candidate_vectors.copy()),dataset.targets,temperature=settings['config']['temperature'])
    old,_=head_from_checkpoint(args.original_checkpoint,settings['revision'])
    fitted,fitted_meta=head_from_checkpoint(run/'fitted_projection',settings['revision'])
    if fitted_meta['epoch']!=summary['epochs_completed']:raise ValueError('Fitted epoch mismatch')
    conditions={
        'original_epoch4':project32(old,features,settings['batch_size']),
        'adamw_epoch1000':project32(fitted,features,settings['batch_size']),
        'least_squares_float64':ls_outputs}
    with torch.no_grad():
        cast=F.linear(features,torch.tensor(theta[:-1].T,dtype=torch.float32),torch.tensor(theta[-1],dtype=torch.float32))
    conditions['least_squares_float32_cast']=cast.numpy()
    least_squares['float32_cast_reconstruction_max_abs_error']=float(np.max(np.abs(cast.numpy().astype(np.float64)-Y)))
    results={name:evaluate(outputs,samples,dataset,criterion,pairs) for name,outputs in conditions.items()}
    # A common float64 affine arithmetic control for the two saved heads.
    for name,head in (('original_epoch4',old),('adamw_epoch1000',fitted)):
        wide=X@head.weight.detach().numpy().astype(np.float64).T+head.bias.detach().numpy().astype(np.float64)
        extra=evaluate(wide,samples,dataset,criterion,pairs)
        results[name]['float64_affine_control']={k:v for k,v in extra.items() if k!='per_query'}
    weight_delta=fitted.weight.detach()-old.weight.detach();bias_delta=fitted.bias.detach()-old.bias.detach()
    weights={'original_weight_frobenius':float(old.weight.detach().norm()),'fitted_weight_frobenius':float(fitted.weight.detach().norm()),
        'original_bias_l2':float(old.bias.detach().norm()),'fitted_bias_l2':float(fitted.bias.detach().norm()),
        'weight_change_frobenius':float(weight_delta.norm()),'bias_change_l2':float(bias_delta.norm()),
        'weight_change_max_abs':float(weight_delta.abs().max()),'changed_weight_elements':int(torch.count_nonzero(weight_delta))}
    # One read-only gradient at the saved endpoint, not another training run.
    pred=F.normalize(fitted(features),dim=1);loss=criterion(pred,torch.tensor([s.target_index for s in samples]))
    gradients=torch.autograd.grad(loss,(fitted.weight,fitted.bias))
    weights['current_endpoint_gradient']={'weight_l2':float(gradients[0].norm()),'bias_l2':float(gradients[1].norm()),
        'all_finite':all(bool(torch.isfinite(g).all()) for g in gradients),
        'scope':'single full-20-query gradient at the saved head; not historical mini-batch gradients; no update performed'}
    history=[json.loads(line) for line in (run/'epochs.jsonl').read_text().splitlines()]
    curves=curve_analysis(history,settings['config'])
    restored_checks={name:{'saved_ranks_match':results[name]['ranks']==summary[key]['unmasked']['ranks'],
        'saved_loss_abs_difference':abs(results[name]['full_repository_infonce']-summary[key]['full_bank_loss'])}
        for name,key in (('original_epoch4','initial'),('adamw_epoch1000','final'))}
    failures=[r for r in results['adamw_epoch1000']['per_query'] if r['target_rank']>1]
    target_geometry=evaluate(Y,samples,dataset,criterion,pairs)
    certificate=unit_ball_certificate(conditions['adamw_epoch1000'],samples,dataset,criterion,pairs)
    suspicious={'fitted_wrong_top1_counts':dict(Counter(r['top_function_id'] for r in failures)),
        'target_direction_min_competitor_margin':target_geometry['min_target_competitor_margin'],
        'target_direction_ranks':target_geometry['ranks']}
    output=args.output_dir;output.mkdir(parents=True)
    _write(output/'feature_geometry.json',geometry)
    _write(output/'least_squares.json',least_squares)
    _write(output/'learning_curves.json',curves)
    _write(output/'weight_changes.json',weights)
    _write(output/'objective_certificate.json',certificate)
    _write(output/'failures.json',failures)
    np.save(output/'feature_cosines.npy',cosine,allow_pickle=False)
    _write(output/'all_conditions.json',results)
    _write(output/'source_failures_pending.json',{'status':'source relevance inspection pending','case_ids':[r['case_id'] for r in failures]})
    if any(sha256(Path(name).read_bytes())!=digest for name,digest in hashes.items()):raise ValueError('An original input changed')
    from .dataset import FrozenQueryDataset
    FrozenQueryDataset(args.train_bundle)
    record={'status':'numerical_diagnosis_complete_source_review_pending','geometry':geometry,
        'least_squares':least_squares,'comparison':{name:{k:v for k,v in value.items() if k!='per_query'} for name,value in results.items()},
        'weights':weights,'learning_curves':curves,'restoration_checks':restored_checks,'objective_certificate':certificate,
        'saved_feature_checks':verification,'code_geometry':suspicious,
        'original_inputs_unchanged':True,'input_sha256':hashes,
        'calculation_policy':'All conditions use identical float64 L2-normalized cosine ranking and ID tie breaking; saved heads use original float32 affine arithmetic, with separate float64 arithmetic controls. LS64 is mathematical capacity; LS32 tests cast-to-actual-head precision.',
        'no_training_or_qwen_forward':True,'analytical_coefficients_saved_as_model':False}
    _write(output/'diagnostics.json',record)
    print(json.dumps({'geometry':geometry,'least_squares':least_squares,
          'comparison':record['comparison'],'weights':weights,'curves':curves,'restore':restored_checks,
          'code_geometry':suspicious},indent=2))


if __name__=='__main__':main()
