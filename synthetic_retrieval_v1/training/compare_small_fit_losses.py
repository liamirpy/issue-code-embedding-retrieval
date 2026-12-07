"""Fixed-budget cosine alignment versus the saved InfoNCE tiny-fit baseline."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load, save_file
from .small_fit import preflight
from .analyze_small_fit import head_from_checkpoint, project32, evaluate, unit, affine_solution
from .loss import RepositoryInfoNCELoss
from .dataset import sha256

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'synthetic_retrieval_v1/results/small_fit_runs/epoch4_verified20_638499_20261025T134615638722438_69199'
CHECKPOINT=Path('/home/amir/retrieval_training_backup/slurm_637294_20261024T193932372128501_84950_17145/epoch_0004')
BUNDLE=ROOT/'synthetic_retrieval_v1/data/training_sets/full_inventory_v1_recovered_frozen'
VERIFY=ROOT/'synthetic_retrieval_v1/results/retrieval_review/epoch4_seed42_v1/manual_verification_20_v1'
OUT=ROOT/'synthetic_retrieval_v1/results/loss_comparison/verified20_v1'

def write(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')

def alignment_loss(predicted,targets):
    return (1-(F.normalize(predicted,dim=-1)*F.normalize(targets,dim=-1)).sum(dim=-1)).mean()

def main():
    torch.set_num_threads(1)
    settings,dataset,samples,pairs=preflight(CHECKPOINT,BUNDLE,VERIFY,OUT)
    paths=[p for base in (RUN,CHECKPOINT,BUNDLE,VERIFY) for p in base.rglob('*') if p.is_file()]
    hashes={str(p):sha256(p.read_bytes()) for p in paths}
    manifest=json.loads((RUN/'features_manifest.json').read_text())
    blob=(RUN/'features.safetensors').read_bytes()
    assert sha256(blob)==manifest['sha256']
    assert manifest['sample_ids']==[s.sample_id for s in samples]
    features=load(blob)['pooled_features'];assert features.shape==(20,1024)
    config=settings['config']; bank=unit(dataset.candidate_vectors)
    indices=torch.tensor([s.target_index for s in samples])
    targets=torch.tensor(dataset.candidate_vectors.copy())[indices]
    criterion=RepositoryInfoNCELoss(torch.tensor(dataset.candidate_vectors.copy()),dataset.targets,temperature=config['temperature'])
    head,_=head_from_checkpoint(CHECKPOINT,settings['revision'])
    baseline,_=head_from_checkpoint(RUN/'fitted_projection',settings['revision'])
    def metrics(outputs):
        result=evaluate(outputs,samples,dataset,criterion,pairs)
        q=unit(outputs);scores=np.sum(q*bank[indices.numpy()],axis=1)
        result.update(mean_target_cosine=float(scores.mean()),cosine_alignment_loss=float(1-scores.mean()),
            median_target_rank=float(np.median(result['ranks'])),rank1_failures=sum(r>1 for r in result['ranks']))
        margins=[r['target_minus_best_competitor_margin'] for r in result['per_query'] if r['target_rank']==1]
        result['minimum_winning_margin']=min(margins) if margins else None
        return result
    OUT.mkdir(parents=True)
    # All-bank geometry: same-repository neighbors only, no clone exclusions.
    inv={r['entry_id']:r for r in map(json.loads,(BUNDLE/'inventory.jsonl').read_text().splitlines())}
    geometry={};neighbors=[];representatives=[]
    for repo in sorted({t.repository for t in dataset.targets}):
        ids=[i for i,t in enumerate(dataset.targets) if t.repository==repo]
        sim=bank[ids]@bank[ids].T;off=sim[np.triu_indices(len(ids),1)];np.fill_diagonal(sim,-np.inf)
        order=np.argsort(-sim,axis=1,kind='stable'); nearest=order[:,0]
        hubs=Counter(int(x) for x in nearest);hubs10=Counter(int(x) for x in order[:,:10].ravel())
        def identity(i):return {'inventory_entry_id':dataset.targets[ids[i]].inventory_entry_id,'function_id':dataset.targets[ids[i]].function_id}
        geometry[repo]={'candidate_count':len(ids),'pair_count':len(off),
            'pair_cosine_quantiles':dict(zip(['min','p25','median','p75','p95','p99','max'],map(float,np.quantile(off,[0,.25,.5,.75,.95,.99,1])))),
            'functions_with_nearest_above':{str(t):int((sim[np.arange(len(ids)),nearest]>t).sum()) for t in (.99,.999,.9999)},
            'nearest_hubs':[dict(identity(i),incoming_nearest=n,incoming_top10=hubs10[i]) for i,n in hubs.most_common(10)],
            'top10_hubs':[dict(identity(i),incoming_top10=n,incoming_nearest=hubs[i]) for i,n in hubs10.most_common(10)]}
        pairs_seen=set();repo_pairs=[]
        for a,b in enumerate(nearest):
            ia,ib=identity(a),identity(int(b));e1=inv[ia['inventory_entry_id']];e2=inv[ib['inventory_entry_id']]
            shared=sorted(set(e1['deduplication']['code_review_group_ids'])&set(e2['deduplication']['code_review_group_ids']))
            row={'repository':repo,'function':ia,'nearest':ib,'cosine':float(sim[a,b]),'shared_clone_proxy_groups':shared,
                 'maximum_possible_pairwise_margin':float(np.linalg.norm(bank[ids[a]]-bank[ids[b]])),
                 'target_direction_pairwise_margin':float(1-sim[a,b])}
            neighbors.append(row)
            key=tuple(sorted((int(a),int(b))))
            if key not in pairs_seen:repo_pairs.append(row);pairs_seen.add(key)
        for clone in (True,False):
            representatives.extend(sorted([r for r in repo_pairs if bool(r['shared_clone_proxy_groups'])==clone],key=lambda r:-r['cosine'])[:2])
    write(OUT/'code_geometry.json',geometry);write(OUT/'nearest_neighbors.json',neighbors);write(OUT/'representative_pairs.json',representatives)
    optimizer=torch.optim.AdamW(head.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    generator=torch.Generator(device='cpu').manual_seed(config['seed'])
    history=[];steps=0
    with (OUT/'alignment_epochs.jsonl').open('x') as log:
        for epoch in range(1001):
            norms=[];online=0.
            if epoch:
                order=torch.randperm(20,generator=generator).tolist()
                for start in range(0,20,config['batch_size']):
                    chosen=order[start:start+config['batch_size']]
                    optimizer.zero_grad(set_to_none=True)
                    loss=alignment_loss(head(features[chosen]),targets[chosen]);loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(head.parameters(),config['gradient_clip_norm'],error_if_nonfinite=True)
                    norms.append(float(norm));optimizer.step();steps+=1;online+=float(loss.detach())*len(chosen)
            result=metrics(project32(head,features,config['batch_size']))
            row={k:v for k,v in result.items() if k!='per_query'}
            row.update(epoch=epoch,online_loss=online/20 if epoch else None,gradient_norms_before_clipping=norms)
            log.write(json.dumps(row)+'\n');history.append(row)
    final=metrics(project32(head,features,config['batch_size']))
    infonce=metrics(project32(baseline,features,config['batch_size']))
    prior=json.loads((RUN/'summary.json').read_text());assert infonce['ranks']==prior['final']['unmasked']['ranks']
    _,ls,_=affine_solution(features.numpy(),dataset.candidate_vectors[indices.numpy()])
    comparisons={'infonce_epoch1000':infonce,'alignment_epoch1000':final,'least_squares_diagnostic':metrics(ls)}
    save_file({k:v.detach().contiguous() for k,v in head.state_dict().items()},str(OUT/'alignment_head.safetensors'))
    assert all(sha256(Path(p).read_bytes())==h for p,h in hashes.items())
    write(OUT/'comparison.json',comparisons)
    write(OUT/'run.json',{'settings':settings,'epochs':1000,'optimizer_steps':steps,'qwen_forward_calls':0,
        'device':'cpu','baseline_device':'cuda','only_planned_difference':'training objective; CPU instead of baseline GPU',
        'selection':'final epoch only; no tuning or held-out issue use','original_input_hashes':hashes,'original_inputs_unchanged':True,
        'code_vector_policy':'unchanged; temporary normalization for cosine only','scope':'20-pair training-fit only'})
    print(json.dumps({k:{m:v[m] for m in ('hit_at_1','hit_at_5','mrr','original_mask_infonce','cosine_alignment_loss','minimum_winning_margin')} for k,v in comparisons.items()},indent=2))

if __name__=='__main__':main()
