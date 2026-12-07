"""Fresh frozen-Qwen alignment with HTTPX excluded from all optimization.

--dry-run validates inputs, masks, global-index mapping and saved random head
without loading Qwen, writing outputs, scoring queries or taking optimizer steps.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from .dataset import FrozenQueryDataset,sha256
from .httpx_holdout import build_split,validate_split,summary,HTTPX
from .synthetic_holdout import QuerySubset
from .model import ProjectionQueryEncoder,MODEL_ID,DEFAULT_INSTRUCTION
from .checkpoint import load_projection_checkpoint
from .httpx_checkpoint import save_projection_checkpoint
from .tokenization import QueryBatchTokenizer
from .loss import RepositoryInfoNCELoss
from .trainer import TrainConfig,_write_json,_append
from .diagnose_training import score_training_retrieval

INITIAL_HASHES={'manifest.json':'3988ed1069cf692ec10dc0f12a581d8e5fc227de1c0e483eb40239dd2a44543e',
                'projection.safetensors':'92f99b5ce54ed6df64ed0d0068942824a39ec0fa6a009ac22b6463681f83038e'}
REVISION='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
TEST_PARTS=('familiar_function_test','httpx_repository_test')


def read(path):return json.loads(Path(path).read_text())


def initial_head(checkpoint):
    checkpoint=Path(checkpoint)
    if {n:sha256((checkpoint/n).read_bytes()) for n in INITIAL_HASHES}!=INITIAL_HASHES:
        raise ValueError('Exact original random epoch_0000 required; trained heads are forbidden')
    backbone=nn.Module();backbone.config=SimpleNamespace(hidden_size=1024,model_type='qwen3')
    with torch.random.fork_rng(devices=[]):model=ProjectionQueryEncoder(backbone,revision=REVISION)
    metadata=load_projection_checkpoint(checkpoint,model)
    if metadata.get('epoch')!=0 or metadata.get('global_steps')!=0:raise ValueError('Initialization is not random epoch zero')
    return model.projection,metadata


class ScopedInfoNCE(nn.Module):
    """Physically omit HTTPX/embargo vectors; retain original external labels."""
    def __init__(self,dataset,allowed,temperature=.07):
        super().__init__()
        if len(allowed)!=len(set(allowed)) or any(type(i) is not int or not 0<=i<len(dataset.targets) for i in allowed):raise ValueError('Invalid optimizer indices')
        if any(dataset.targets[i].repository==HTTPX for i in allowed):raise ValueError('HTTPX optimizer candidate exposure')
        self.global_indices=tuple(allowed)
        mapping=torch.full((len(dataset.targets),),-1,dtype=torch.long)
        for local,global_ in enumerate(allowed):mapping[global_]=local
        self.register_buffer('global_to_local',mapping)
        vectors=torch.tensor(np.array(dataset.candidate_vectors[allowed],copy=True),dtype=torch.float32)
        self.core=RepositoryInfoNCELoss(vectors,tuple(dataset.targets[i] for i in allowed),temperature=temperature)
    def local_targets(self,indices):
        if indices.ndim!=1 or indices.dtype not in (torch.int32,torch.int64) or not bool(((indices>=0)&(indices<len(self.global_to_local))).all()):raise ValueError('Invalid global target label')
        local=self.global_to_local[indices.to(self.global_to_local.device)]
        if not bool((local>=0).all()):raise ValueError('Forbidden HTTPX/embargo positive passed to optimizer')
        return local
    def forward(self,queries,global_targets):return self.core(queries,self.local_targets(global_targets))


def fixed_schedule(trace,ids):
    wanted=set(ids);result={}
    if len(wanted)!=len(ids):raise ValueError('Duplicate training IDs')
    for epoch in range(1,11):
        order=[sid for row in trace if row['epoch']==epoch for sid in row['sample_ids'] if sid in wanted]
        if len(order)!=len(wanted) or set(order)!=wanted:raise ValueError('Incomplete/repeated training order')
        result[str(epoch)]=[order[i:i+8] for i in range(0,len(order),8)]
    return result


def prepare(args):
    out=args.output_dir.resolve();bundle=args.train_bundle.resolve();split_dir=args.split_dir.resolve();original=args.original_run.resolve()
    if out.exists() or out.is_symlink():raise ValueError('Fresh output required')
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in (bundle,split_dir,original)):raise ValueError('Output overlaps immutable inputs')
    dataset=FrozenQueryDataset(bundle);manifest=read(split_dir/'manifest.json');blob=(split_dir/'split.json').read_bytes()
    if manifest['kind']!='httpx_repository_holdout' or sha256(blob)!=manifest['files']['split.json']:raise ValueError('Split hash/kind mismatch')
    if sha256((bundle/'manifest.json').read_bytes())!=manifest['training_bundle_manifest_sha256']:raise ValueError('Wrong training bundle')
    split=json.loads(blob);validate_split(dataset,split)
    if split!=build_split(dataset):raise ValueError('Split differs from fixed protocol')
    head,metadata=initial_head(original/'epoch_0000')
    cfg=TrainConfig(**metadata['config']);cfg.validate()
    if asdict(cfg)!=asdict(TrainConfig(device='cuda')):raise ValueError('Original hyperparameters differ from fixed ten-epoch protocol')
    tokens=metadata['provenance']['tokenization']
    if not (tokens['model_id']==MODEL_ID and tokens['revision']==REVISION and tokens['instruction']==DEFAULT_INSTRUCTION and tokens['max_length']==1024 and tokens['padding_side']=='left' and tokens['truncation_side']=='right'):raise ValueError('Unexpected tokenizer policy')
    if metadata['provenance']['training_bundle_manifest_sha256']!=manifest['training_bundle_manifest_sha256']:raise ValueError('Initial run used a different synthetic bundle')
    trace=[json.loads(line) for line in (original/'steps.jsonl').read_text().splitlines() if line.strip()]
    schedule=fixed_schedule(trace,split['partitions']['train'])
    criterion=ScopedInfoNCE(dataset,split['optimizer_candidate_indices'],temperature=cfg.temperature)
    labels=torch.tensor([s.target_index for s in dataset.samples if s.sample_id in set(split['partitions']['train'])])
    local=criterion.local_targets(labels);mask=criterion.core.candidate_mask[local]
    if not bool(mask[torch.arange(len(local)),local].all()) or not bool((mask.sum(dim=1)>=2).all()):raise ValueError('Positive lost or no eligible negative')
    if len(criterion.core.targets)!=466 or len(split['partitions']['train'])!=523:raise ValueError('Unexpected fixed protocol counts')
    paths=[bundle/'manifest.json',split_dir/'manifest.json',split_dir/'split.json',original/'steps.jsonl']
    paths+=[original/'epoch_0000'/name for name in INITIAL_HASHES]
    hashes={str(p.resolve()):sha256(p.read_bytes()) for p in paths}
    audit={'full_catalog_candidates':len(dataset.targets),'optimizer_candidates':len(criterion.core.targets),
           'optimizer_httpx_candidates':0,'train_positive_indices_retained':True,
           'global_target_indices_mapped_explicitly':True,'all_train_queries_have_negatives':True,
           'minimum_eligible_candidates':int(mask.sum(dim=1).min()),
           'candidate_banks_for_scoring':manifest['evaluation_candidates_by_repository']}
    return dataset,split,metadata,cfg,schedule,criterion,hashes,audit


def require_training_batch(ids,allowed):
    if not ids or any(sid not in allowed for sid in ids):raise ValueError('Non-training query in optimizer batch')


def score(model,batcher,dataset,split,part):
    view=QuerySubset(dataset,split['partitions'][part])
    result=score_training_retrieval(model,batcher,view,batch_size=8,detailed_scores=True)
    result.update(partition=part,role={'train':'training_fit','synthetic_dev':'checkpoint_selection','familiar_function_test':'test_once_unseen_familiar_functions','httpx_repository_test':'test_once_unseen_repository'}[part])
    result['overall']['median_target_rank']=float(np.median([r['target_rank'] for r in result['per_query']]))
    return result


def write_new(path,value):
    with Path(path).open('x') as f:f.write(json.dumps(value,indent=2,allow_nan=False)+'\n')


def score_tests(model,batcher,dataset,split,out,epoch):
    marker=read(out/'selection_frozen.json')
    if marker['best_epoch']!=epoch or not marker['selected_only_by_synthetic_dev']:raise ValueError('Selection not frozen')
    if any((out/(p+'_once.json')).exists() for p in TEST_PARTS):raise ValueError('Test scoring already recorded; do not repeat')
    if marker['checkpoint_sha256']!={n:sha256((out/f'epoch_{epoch:04d}'/n).read_bytes()) for n in INITIAL_HASHES}:raise ValueError('Selected checkpoint changed')
    model.requires_grad_(False);model.eval()
    results={}
    for part in TEST_PARTS:
        results[part]=score(model,batcher,dataset,split,part);write_new(out/(part+'_once.json'),results[part])
    return results


def train(args,ready):
    dataset,split,metadata,cfg,schedule,criterion,hashes,audit=ready
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise ValueError('Original CUDA BF16 environment required')
    for package in ('torch','transformers','numpy'):
        if version(package)!=metadata['provenance']['runtime'][package]:raise ValueError('Runtime differs from original: '+package)
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    batcher=QueryBatchTokenizer.from_pretrained(revision=REVISION,instruction=DEFAULT_INSTRUCTION,max_length=1024,local_files_only=True)
    model=ProjectionQueryEncoder.from_pretrained(revision=REVISION,device='cuda',dtype=torch.bfloat16,local_files_only=True)
    load_projection_checkpoint(args.original_run/'epoch_0000',model)
    head,_=initial_head(args.original_run/'epoch_0000')
    if any(not torch.equal(v.cpu(),head.state_dict()[k]) for k,v in model.projection.state_dict().items()):raise ValueError('Exact random head restoration failed')
    if any(p.requires_grad for p in model.encoder.parameters()) or sum(p.numel() for p in model.trainable_parameters())!=262400:raise ValueError('Trainable parameter scope changed')
    criterion=criterion.to('cuda');optimizer=torch.optim.AdamW(model.trainable_parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    out=args.output_dir;out.parent.mkdir(parents=True,exist_ok=True);out.mkdir()
    source_names=('train_httpx_holdout.py','httpx_holdout.py','httpx_checkpoint.py','synthetic_holdout.py','model.py','loss.py','tokenization.py','diagnose_training.py')
    provenance={'original_initialization_provenance':metadata['provenance'],'input_sha256':hashes,
        'source_sha256':{name:sha256((Path(__file__).parent/name).read_bytes()) for name in source_names},
        'protocol':{'split_id':split['split_id'],'selection':'synthetic_dev MRR only; earliest tie including epoch0',
            'optimizer_bank':audit,'test_policy':'Both tests scored once after selection; no real issues or Rich loaded',
            'training_order':'original epoch shuffle filtered to training IDs and repacked at batch8'},
        'runtime':{name:version(name) for name in ('torch','transformers','numpy')}}
    for name in source_names:
        dest=out/'sources'/name;dest.parent.mkdir(exist_ok=True);dest.write_bytes((Path(__file__).parent/name).read_bytes())
    _write_json(out/'run.json',{'status':'running','config':asdict(cfg),'provenance':provenance})
    _write_json(out/'split_summary.json',summary(dataset,split));_write_json(out/'batch_schedule.json',schedule)
    allowed=set(split['partitions']['train']);lookup={s.sample_id:i for i,s in enumerate(dataset.samples)}
    best=None;best_epoch=None;steps=0;started=time.perf_counter()
    try:
        for epoch in range(11):
            total=0.;seen=0
            if epoch:
                model.train()
                for batch_number,ids in enumerate(schedule[str(epoch)],1):
                    require_training_batch(ids,allowed)
                    batch=batcher([dataset[lookup[sid]] for sid in ids])
                    if list(batch['sample_ids'])!=ids:raise ValueError('Tokenizer batch identity changed')
                    optimizer.zero_grad(set_to_none=True)
                    predictions=model(input_ids=batch['input_ids'].to('cuda'),attention_mask=batch['attention_mask'].to('cuda'))
                    loss=criterion(predictions,batch['target_indices']);loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(list(model.trainable_parameters()),cfg.gradient_clip_norm,error_if_nonfinite=True)
                    optimizer.step()
                    if not all(bool(torch.isfinite(p).all()) for p in model.projection.parameters()):raise ValueError('Nonfinite head')
                    steps+=1;seen+=len(ids);total+=float(loss.detach())*len(ids)
                    _append(out/'steps.jsonl',{'epoch':epoch,'batch':batch_number,'global_step':steps,'sample_ids':ids,'loss':float(loss.detach()),'gradient_norm_before_clip':float(norm)})
            training=score(model,batcher,dataset,split,'train');dev=score(model,batcher,dataset,split,'synthetic_dev')
            metric=dev['overall']['mrr'];checkpoint=f'epoch_{epoch:04d}'
            save_projection_checkpoint(out/checkpoint,model,metadata={'epoch':epoch,'global_steps':steps,'config':asdict(cfg),'provenance':provenance,'selection_metric':'synthetic_dev_exact_target_mrr','synthetic_dev':dev['overall']})
            write_new(out/f'train_epoch_{epoch:04d}.json',training);write_new(out/f'synthetic_dev_epoch_{epoch:04d}.json',dev)
            _append(out/'epochs.jsonl',{'epoch':epoch,'global_steps':steps,'online_train_loss':total/seen if seen else None,'train':training['overall'],'synthetic_dev':dev['overall']})
            if best is None or metric>best:
                best,best_epoch=metric,epoch
                _write_json(out/'best.json',{'epoch':epoch,'checkpoint':checkpoint,'selection_metric':'synthetic_dev_exact_target_mrr','selection_score':metric})
            print(f'epoch {epoch}/10: train MRR={training["overall"]["mrr"]:.6f}; dev MRR={metric:.6f}; best={best_epoch}',flush=True)
        chosen=out/f'epoch_{best_epoch:04d}'
        write_new(out/'selection_frozen.json',{'best_epoch':best_epoch,'checkpoint':chosen.name,'selected_only_by_synthetic_dev':True,'test_scores_seen':False,'checkpoint_sha256':{n:sha256((chosen/n).read_bytes()) for n in INITIAL_HASHES}})
        load_projection_checkpoint(chosen,model)
        tests=score_tests(model,batcher,dataset,split,out,best_epoch)
        selected={'train':read(out/f'train_epoch_{best_epoch:04d}.json')['overall'],'synthetic_dev':read(out/f'synthetic_dev_epoch_{best_epoch:04d}.json')['overall'],**{p:r['overall'] for p,r in tests.items()}}
        write_new(out/'comparison.json',{'selected_epoch':best_epoch,**selected})
        lines=['# HTTPX near-domain repository holdout','',f'Selected epoch: {best_epoch}, using only synthetic development MRR.','',
               '| Partition | Queries | Hit@1 | Hit@5 | Hit@10 | MRR | Median rank |','|---|---:|---:|---:|---:|---:|---:|']
        for part,r in selected.items():lines.append(f"| {part} | {r['query_count']} | {r['hit_at_k']['1']:.4f} | {r['hit_at_k']['5']:.4f} | {r['hit_at_k']['10']:.4f} | {r['mrr']:.6f} | {r['median_target_rank']} |")
        lines+=['','HTTPX was excluded from positive queries and optimizer candidates. Familiar held-out targets could appear as negatives. The same frozen query encoder and affine architecture were used.','',
                'Both test partitions were scored once after selection. Full per-query ranks, margins, candidate counts and query-type/repository breakdowns are saved. Query styles, banks and function difficulty can still differ. Poor HTTPX results would not by themselves prove a specific architecture or topic cause; compare training fit and the familiar-function holdout. No Rich or real-issue evaluation was loaded.']
        (out/'report.md').write_text('\n'.join(lines)+'\n')
        FrozenQueryDataset(args.train_bundle)
        if any(sha256(Path(path).read_bytes())!=expected for path,expected in hashes.items()):raise ValueError('Original inputs changed')
        _write_json(out/'summary.json',{'status':'complete','epochs_completed':10,'global_steps':steps,'best_epoch':best_epoch,'best_score':best,'test_partitions_scored_once':list(TEST_PARTS),'wall_seconds':time.perf_counter()-started})
        _write_json(out/'run.json',{'status':'complete','config':asdict(cfg),'provenance':provenance})
        print(f'Complete: {out}',flush=True)
    except BaseException as error:
        _write_json(out/'run.json',{'status':'failed','error':str(error),'global_steps':steps,'config':asdict(cfg),'provenance':provenance});raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('original-run','train-bundle','split-dir','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--dry-run',action='store_true');args=p.parse_args(argv)
    try:
        ready=prepare(args)
        if args.dry_run:
            dataset,split,_metadata,cfg,schedule,_criterion,hashes,audit=ready
            print(json.dumps({'mode':'dry_run','split':summary(dataset,split),'config':asdict(cfg),'candidate_audit':audit,
                'training_batches_per_epoch':len(schedule['1']),'optimizer_steps_planned':sum(map(len,schedule.values())),
                'initialization':'exact original epoch_0000; no epoch4 weights loaded','selection':'synthetic_dev MRR only; earliest tie',
                'test_policy':'two test groups scored once after selection','input_sha256':hashes,'encoder_loaded':False,'queries_scored':False,'optimizer_steps':0,'output_created':False},indent=2));return 0
        train(args,ready)
    except (ValueError,RuntimeError,OSError,KeyError,TypeError) as error:p.exit(1,f'Cannot run HTTPX holdout: {error}\n')
    return 0

if __name__=='__main__':raise SystemExit(main())
