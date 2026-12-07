"""One fresh projection-only InfoNCE run with grouped synthetic holdouts."""
import argparse,json,time
from dataclasses import asdict
from pathlib import Path
import torch
from .synthetic_holdout import load_split,QuerySubset,PARTS,split_summary
from .dataset import sha256,FrozenQueryDataset
from .evaluate import selected_checkpoint_settings
from .full_alignment import head_from_checkpoint,margins,select_best
from .model import ProjectionQueryEncoder
from .tokenization import QueryBatchTokenizer
from .loss import RepositoryInfoNCELoss
from .checkpoint import load_projection_checkpoint,save_projection_checkpoint
from .trainer import TrainConfig,_write_json,_append,_validate
from .diagnose_training import score_training_retrieval
from .validation import load_validation_bundle


def read(path):return json.loads(Path(path).read_text())

def filtered_batches(trace,epoch,train_ids,batch_size=8):
    allowed=set(train_ids)
    order=[sid for row in trace if row['epoch']==epoch for sid in row['sample_ids'] if sid in allowed]
    if len(order)!=len(allowed) or set(order)!=allowed:raise ValueError('Filtered baseline schedule misses/repeats training rows')
    return [order[start:start+batch_size] for start in range(0,len(order),batch_size)]


def score(model,batcher,view,partition):
    result=score_training_retrieval(model,batcher,view,batch_size=8,detailed_scores=True)
    result['partition']=partition
    result['role']={'train':'synthetic_training_fit','synthetic_dev':'synthetic_checkpoint_selection','synthetic_test':'group_held_out_synthetic_test_once'}[partition]
    result['overall'].update(margins(result['per_query']))
    for field,group in (('query_type','by_query_type'),('repository','by_repository')):
        for value in result[group]:result[group][value].update(margins([r for r in result['per_query'] if r[field]==value]))
    return result


def prepare(a):
    if a.output_dir.exists() or a.output_dir.is_symlink():raise ValueError('Fresh run directory required')
    for source in (a.train_bundle,a.split_dir,a.original_run,a.real_validation_bundle):
        if a.output_dir.resolve().is_relative_to(source.resolve()):raise ValueError('Output overlaps an immutable input')
    d,split=load_split(a.train_bundle,a.split_dir)
    settings,reference=selected_checkpoint_settings(a.original_run/'epoch_0004')
    _,initial=head_from_checkpoint(a.original_run/'epoch_0000',settings['revision'])
    if initial['epoch']!=0 or initial['global_steps']!=0:raise ValueError('Need the exact original random projection')
    if initial['provenance']!=reference['provenance']:raise ValueError('Initialization provenance differs')
    if sha256((a.train_bundle/'manifest.json').read_bytes())!=reference['provenance']['training_bundle_manifest_sha256']:raise ValueError('Different original synthetic bundle')
    cfg=TrainConfig(**initial['config']);cfg.validate()
    if (cfg.epochs,cfg.batch_size,cfg.learning_rate,cfg.weight_decay,cfg.seed,cfg.gradient_clip_norm,cfg.temperature)!=(10,8,.001,.0001,42,1.,.07):raise ValueError('Unexpected baseline config')
    trace=[json.loads(x) for x in (a.original_run/'steps.jsonl').read_text().splitlines()]
    schedule={str(e):filtered_batches(trace,e,split['partitions']['train']) for e in range(1,11)}
    real=load_validation_bundle(a.real_validation_bundle)
    if real.manifest_sha256!=reference['provenance']['validation_bundle_manifest_sha256']:raise ValueError('Real development bundle differs')
    paths=[a.train_bundle/'manifest.json',a.split_dir/'split.json',a.split_dir/'manifest.json',a.original_run/'steps.jsonl',a.real_validation_bundle/'manifest.json']
    paths += [a.original_run/f'epoch_{e:04d}'/f for e in (0,4) for f in ('manifest.json','projection.safetensors')]
    hashes={str(p.resolve()):sha256(p.read_bytes()) for p in paths}
    return d,split,settings,reference,cfg,schedule,real,hashes


def train(a,ready):
    d,split,settings,reference,cfg,schedule,real,hashes=ready
    if not torch.cuda.is_available():raise ValueError('GPU required; do not silently alter device/precision')
    from importlib.metadata import version
    for package in ('torch','transformers'):
        if version(package)!=reference['provenance']['runtime'][package]:raise ValueError('Core runtime differs from baseline: '+package)
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    batcher=QueryBatchTokenizer.from_pretrained(revision=settings['revision'],instruction=settings['instruction'],max_length=settings['max_length'],local_files_only=True)
    model=ProjectionQueryEncoder.from_pretrained(revision=settings['revision'],device='cuda',dtype=torch.bfloat16,local_files_only=True)
    load_projection_checkpoint(a.original_run/'epoch_0000',model)
    if any(p.requires_grad for p in model.encoder.parameters()):raise ValueError('Encoder must remain frozen')
    if sum(p.numel() for p in model.trainable_parameters())!=262400:raise ValueError('Only original affine parameters may train')
    criterion=RepositoryInfoNCELoss(torch.tensor(d.candidate_vectors.copy()),d.targets,temperature=.07).to('cuda')
    optimizer=torch.optim.AdamW(model.trainable_parameters(),lr=.001,weight_decay=.0001)
    views={part:QuerySubset(d,split['partitions'][part]) for part in PARTS}
    lookup={s.sample_id:i for i,s in enumerate(d.samples)}
    out=a.output_dir;out.parent.mkdir(parents=True,exist_ok=True);out.mkdir()
    protocol={'model':'frozen pinned Qwen + original affine head','loss':'original RepositoryInfoNCELoss',
        'selection_metric':'synthetic_dev_exact_target_mrr','selection_ties':'earliest including epoch0',
        'test_policy':'synthetic_test scored once, after checkpoint frozen; no epoch test scores',
        'real_development_policy':'16 real issues scored once after selection/test; diagnostic only, never checkpoint selection',
        'batching':'original full-data epoch order filtered to training IDs then repacked at batch8',
        'candidate_policy':split['candidate_policy'],'dataset_changes':'query partitioning only; no text/target/vector changes',
        'split_id':split['split_id'],'split_sha256':sha256((a.split_dir/'split.json').read_bytes())}
    provenance={**reference['provenance'],'protocol':protocol,'input_sha256':hashes,
        'source_sha256':{n:sha256((Path(__file__).parent/n).read_bytes()) for n in ('train_synthetic_holdout.py','synthetic_holdout.py','model.py','loss.py','tokenization.py','diagnose_training.py','validation.py')}}
    _write_json(out/'run.json',{'status':'running','config':asdict(cfg),'provenance':provenance})
    _write_json(out/'split_summary.json',split_summary(d,split));_write_json(out/'batch_schedule.json',schedule)
    best=None;best_epoch=None;steps=0;start=time.perf_counter()
    try:
        for epoch in range(11):
            total=0.;count=0
            if epoch:
                model.train()
                for i,sids in enumerate(schedule[str(epoch)]):
                    batch=batcher([d[lookup[sid]] for sid in sids])
                    if list(batch['sample_ids'])!=sids:raise ValueError('Actual batch differs from fixed schedule')
                    optimizer.zero_grad(set_to_none=True)
                    output=model(input_ids=batch['input_ids'].to('cuda'),attention_mask=batch['attention_mask'].to('cuda'))
                    loss=criterion(output,batch['target_indices']);loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(list(model.trainable_parameters()),1.,error_if_nonfinite=True);optimizer.step()
                    if not all(bool(torch.isfinite(p).all()) for p in model.projection.parameters()):raise ValueError('Nonfinite projection')
                    steps+=1;count+=len(sids);total+=float(loss.detach())*len(sids)
                    _append(out/'steps.jsonl',{'epoch':epoch,'step':i+1,'global_step':steps,'sample_ids':sids,'loss':float(loss.detach()),'gradient_norm_before_clip':float(norm)})
            training=score(model,batcher,views['train'],'train');dev=score(model,batcher,views['synthetic_dev'],'synthetic_dev')
            metric=dev['overall']['mrr'];checkpoint=f'epoch_{epoch:04d}'
            save_projection_checkpoint(out/checkpoint,model,metadata={'epoch':epoch,'global_steps':steps,'config':asdict(cfg),'provenance':provenance,
                'selection_metric':'synthetic_dev_exact_target_mrr','synthetic_dev':dev['overall'],'train_loss':total/count if count else None})
            _write_json(out/f'train_epoch_{epoch:04d}.json',training);_write_json(out/f'synthetic_dev_epoch_{epoch:04d}.json',dev)
            _append(out/'epochs.jsonl',{'epoch':epoch,'global_steps':steps,'online_train_loss':total/count if count else None,'train':{k:v for k,v in training.items() if k!='per_query'},'synthetic_dev':{k:v for k,v in dev.items() if k!='per_query'}})
            if select_best(best,metric):
                best,best_epoch=metric,epoch
                _write_json(out/'best.json',{'epoch':epoch,'checkpoint':checkpoint,'selection_metric':'synthetic_dev_exact_target_mrr','selection_score':metric})
            print(f'epoch {epoch}/10: train MRR={training["overall"]["mrr"]:.6f}; train Hit@1={training["overall"]["hit_at_k"]["1"]:.4f}; synthetic-dev MRR={metric:.6f}; best={best_epoch}',flush=True)
        # Freeze selection BEFORE exposing any test or real-development scores.
        _write_json(out/'selection_frozen.json',{'best_epoch':best_epoch,'checkpoint':f'epoch_{best_epoch:04d}','selected_only_by_synthetic_dev':True,'test_scores_seen':False,'real_scores_seen':False})
        load_projection_checkpoint(out/f'epoch_{best_epoch:04d}',model);model.requires_grad_(False);model.eval()
        test=score(model,batcher,views['synthetic_test'],'synthetic_test');_write_json(out/'synthetic_test_once.json',test)
        real_metrics,_=_validate(model,batcher,real,8);_write_json(out/'real_development_diagnostic_once.json',real_metrics)
        selected_train=read(out/f'train_epoch_{best_epoch:04d}.json');selected_dev=read(out/f'synthetic_dev_epoch_{best_epoch:04d}.json')
        report={'selected_epoch':best_epoch,'train':selected_train['overall'],'synthetic_dev':selected_dev['overall'],'synthetic_test':test['overall'],
            'real_development_diagnostic':{k:real_metrics[k] for k in ('mrr_all','mrr_covered','hit_at_k')},'interpretation_limit':'Grouped holdout tests unseen positive associations in familiar repos; it cannot isolate sentence wording from label quality, function difficulty or code geometry.'}
        _write_json(out/'comparison.json',report)
        lines=['# Grouped synthetic holdout diagnostic','','Selected only by synthetic development MRR. Synthetic test scored once after selection, real development scored afterward only as a diagnostic.','',
            '| Set | Queries | Hit@1 | Hit@5 | Hit@10 | MRR | Median rank |','|---|---:|---:|---:|---:|---:|---:|']
        for name in ('train','synthetic_dev','synthetic_test'):
            r=report[name];lines.append(f'| {name} | {r["query_count"]} | {r["hit_at_k"]["1"]:.4f} | {r["hit_at_k"]["5"]:.4f} | {r["hit_at_k"]["10"]:.4f} | {r["mrr"]:.6f} | {r["median_target_rank"]} |')
        lines+=['',f'Selected epoch: {best_epoch}. Real-development MRR after selection: {real_metrics["mrr_all"]:.6f}.','',
            'Train/dev/test have disjoint target/clone-connected components and normalized exact query text. Clone groups are existing syntactic proxies, not exhaustive semantic-equivalence labels. The full 782-code-vector bank is unchanged and visible to the loss as fixed candidate negatives; this is not an unseen-repository test.','',
            'All previous models trained on all 1,165 queries and cannot supply uncontaminated scores on this new synthetic test. This model starts from the original random head. Training uses 815 queries rather than 1,165, so its real score is not a clean wording-change comparison with old full-data runs.','',
            'High synthetic-test retrieval with weak real-development retrieval strengthens a distribution/label/snapshot/difficulty mismatch hypothesis, not proof that generated wording alone is wrong. Poor synthetic-test scores would also be compatible with limited generalization, optimization or code-space issues. Do not tune against this test after viewing its result.','',
            'No familiar/Rich issues are loaded or evaluated. No follow-up run, new generator, architecture or loss is launched. All per-query ranks/scores/margins and type/repository breakdowns are retained.','']
        (out/'report.md').write_text('\n'.join(lines)+'\n')
        FrozenQueryDataset(a.train_bundle)
        if any(sha256(Path(f).read_bytes())!=h for f,h in hashes.items()):raise ValueError('Input changed during run')
        _write_json(out/'summary.json',{'status':'complete','epochs_completed':10,'global_steps':steps,'best_epoch':best_epoch,'best_score':best,
            'selection_metric':'synthetic_dev_exact_target_mrr','synthetic_test_scored_once':True,'real_development_for_selection':False,'original_inputs_unchanged':True,'wall_seconds':time.perf_counter()-start})
        _write_json(out/'run.json',{'status':'complete','config':asdict(cfg),'provenance':provenance})
        print(f'Synthetic test: MRR={test["overall"]["mrr"]:.6f}; Hit@1={test["overall"]["hit_at_k"]["1"]:.4f}',flush=True)
        print(f'Saved synthetic holdout experiment: {out}',flush=True)
    except BaseException as error:
        _write_json(out/'run.json',{'status':'failed','error':str(error),'global_steps':steps,'config':asdict(cfg),'provenance':provenance});raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('original-run','train-bundle','split-dir','real-validation-bundle','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--dry-run',action='store_true');a=p.parse_args(argv)
    try:
        ready=prepare(a)
        if a.dry_run:
            print(json.dumps({'mode':'dry_run','split':split_summary(ready[0],ready[1]),'candidate_functions':len(ready[0].targets),'config':asdict(ready[4]),
                'training_batches_per_epoch':len(ready[5]['1']),'initialization':'exact original epoch_0000','selection':'synthetic_dev_mrr; earliest tie',
                'synthetic_test':'one scoring after selection','real_development':'one post-selection diagnostic only','input_sha256':ready[7],'encoder_loaded':False,'output_created':False},indent=2));return 0
        train(a,ready)
    except (ValueError,OSError,RuntimeError) as error:p.exit(1,f'Cannot run synthetic holdout: {error}\n')
    return 0

if __name__=='__main__':raise SystemExit(main())
