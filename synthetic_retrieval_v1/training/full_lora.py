"""One controlled q/v LoRA + original InfoNCE experiment, with mandatory sanity."""
import argparse,json,platform,subprocess,sys,time
from dataclasses import asdict
from importlib.metadata import distributions,version
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .full_alignment import preflight,verify_batch_order,margins,stability,select_best
from .checkpoint import load_projection_checkpoint
from .dataset import FrozenQueryDataset,sha256
from .diagnose_training import score_training_retrieval
from .loss import RepositoryInfoNCELoss
from .model import ProjectionQueryEncoder
from .tokenization import QueryBatchTokenizer
from .trainer import _write_json,_append,_validate
from .lora_model import LoRAQueryEncoder,LORA_CONFIG,PEFT_VERSION,base_fingerprint
from .lora_checkpoint import save_lora_checkpoint
from .lora_sanity import optimizer_for,gradient_audit,verify_before_training

PROTOCOL={'architecture':'Qwen3 base frozen + q/v LoRA + existing affine head',
 'lora':LORA_CONFIG,'adapter_learning_rate':.0002,'projection_learning_rate':.001,
 'loss':'unchanged RepositoryInfoNCELoss','temperature':.07,'schedule':'constant',
 'batch_size':8,'epochs':10,'seed':42,'weight_decay':.0001,'global_gradient_clip':1.,
 'encoder_dtype':'bfloat16','adapter_dtype':'float32','projection_dtype':'float32',
 'gradient_checkpointing':False,'gradient_accumulation':1,'cached_training_features':False,
 'initialization':'original epoch_0000 head; normally initialized LoRA A / zero B',
 'selection':'all16 development MRR; earliest tie including epoch0',
 'sanity':'one temporary synthetic-only optimizer update; all trainables/RNG restored; optimizer discarded'}


def read(path):return json.loads(Path(path).read_text())
def dependencies():
    needed={'peft':PEFT_VERSION,'accelerate':'1.12.0'}
    for name,wanted in needed.items():
        try:actual=version(name)
        except Exception as e:raise ValueError('Missing '+name+'; install the explicit requirements-lora.txt without upgrading the base environment') from e
        if actual!=wanted:raise ValueError(f'Expected {name}=={wanted}, found {actual}; do not silently change packages')
    import peft
    return {name:version(name) for name in ('torch','transformers','peft','accelerate','numpy','safetensors','huggingface-hub')}


def prepare(args):
    ready=preflight(args.original_run,args.train_bundle,args.validation_bundle,args.output_dir)
    if args.output_dir.resolve().is_relative_to(args.infonce_history.resolve()):raise ValueError('Output overlaps reference predictions')
    if read(args.infonce_history/'summary.json').get('status')!='complete':raise ValueError('Need complete original read-only predictions')
    ids=[s.sample_id for s in ready[4].samples]
    for e in range(11):
        path=args.infonce_history/f'infonce_training_epoch_{e:04d}.json';report=read(path)
        if [r['sample_id'] for r in report['per_query']]!=ids:raise ValueError('Original prediction rows differ')
        if [r['inventory_entry_id'] for r in report['per_query']]!=[ready[4].targets[s.target_index].inventory_entry_id for s in ready[4].samples]:raise ValueError('Original target IDs differ')
        ready[7][str(path.resolve())]=sha256(path.read_bytes())
    return ready


def nearest_cosines(dataset):
    bank=dataset.candidate_vectors.astype(np.float64);bank/=np.linalg.norm(bank,axis=1,keepdims=True)
    result={}
    for i,t in enumerate(dataset.targets):
        result[t.inventory_entry_id]=max(float(bank[i]@bank[j]) for j,u in enumerate(dataset.targets) if i!=j and t.repository==u.repository)
    return result


def enrich(report,nearest):
    rows=report['per_query'];report['overall'].update(margins(rows))
    for field,group in (('query_type','by_query_type'),('repository','by_repository')):
        for value in report[group]:report[group][value].update(margins([r for r in rows if r[field]==value]))
    report['by_nearest_code_similarity']={}
    for threshold in (.99,.999,.9999):
        for close in (True,False):
            subset=[r for r in rows if (nearest[r['inventory_entry_id']]>threshold)==close]
            report['by_nearest_code_similarity'][f'nearest_gt_{threshold}={close}']={
                'query_count':len(subset),'distinct_targets':len({r['inventory_entry_id'] for r in subset}),
                'mrr':sum(1/r['target_rank'] for r in subset)/len(subset) if subset else None,
                'hit_at_k':{str(k):sum(r['target_rank']<=k for r in subset)/len(subset) if subset else None for k in (1,5,10)},
                'mean_signed_margin':float(np.mean([r['target_minus_best_competitor_margin'] for r in subset])) if subset else None}
    for r in rows:r['target_nearest_code_cosine']=nearest[r['inventory_entry_id']]
    return report


def run(args,ready,versions):
    settings,selected,initial_meta,config,d,v,trace,hashes=ready
    if not torch.cuda.is_available():raise ValueError('Use allocated H200 GPU; do not silently change device or precision')
    original_runtime=initial_meta['provenance']['runtime']
    for name in ('torch','transformers'):
        if versions[name]!=original_runtime[name]:raise ValueError('Core library differs from baseline: '+name+'; preserve original environment versions')
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.cuda.reset_peak_memory_stats()
    load_started=time.perf_counter()
    batcher=QueryBatchTokenizer.from_pretrained(revision=settings['revision'],max_length=settings['max_length'],instruction=settings['instruction'],local_files_only=True)
    base=ProjectionQueryEncoder.from_pretrained(revision=settings['revision'],device='cuda',dtype=torch.bfloat16,local_files_only=True)
    model=LoRAQueryEncoder(base.encoder,revision=settings['revision']);del base
    load_projection_checkpoint(args.original_run/'epoch_0000',model)
    audit=model.parameter_audit()
    if bool(getattr(model.encoder.get_base_model(),'is_gradient_checkpointing',False)):raise ValueError('Unexpected gradient checkpointing; stop rather than changing strategy')
    if audit['base_dtypes']!=['torch.bfloat16']:raise ValueError('Base precision changed')
    criterion=RepositoryInfoNCELoss(torch.tensor(d.candidate_vectors.copy()),d.targets,temperature=.07).to('cuda')
    out=args.output_dir;out.parent.mkdir(parents=True,exist_ok=True);out.mkdir()
    provenance={**initial_meta['provenance'],'experiment':'lora_qv_InfoNCE','protocol':PROTOCOL,'runtime_versions':versions,
        'parameter_audit':audit,'original_input_sha256':hashes,
        'source_sha256':{name:sha256((Path(__file__).parent/name).read_bytes()) for name in ('full_lora.py','lora_model.py','lora_sanity.py','lora_checkpoint.py','loss.py','model.py','tokenization.py','validation.py','diagnose_training.py')}}
    _write_json(out/'run.json',{'status':'sanity_running','config':asdict(config),'provenance':provenance})
    _write_json(out/'environment.json',{'python':sys.version,'platform':platform.platform(),'gpu':torch.cuda.get_device_name(),
        'cuda_build':torch.version.cuda,'packages':sorted([{'name':x.metadata['Name'],'version':x.version} for x in distributions()],key=lambda x:x['name'].lower())})
    print('Trainable parameter audit:',json.dumps({k:audit[k] for k in ('adapter_parameters','projection_parameters','total_trainable_parameters','frozen_base_parameters')}),flush=True)
    steps=0;started=None
    try:
        ids={s.sample_id:i for i,s in enumerate(d.samples)}
        first=batcher([d[ids[sid]] for sid in trace[0]['sample_ids']])
        sanity=verify_before_training(model,first,criterion,out)
        sanity.update(original_projection_initialization_sha256=sha256((args.original_run/'epoch_0000/projection.safetensors').read_bytes()),parameter_audit=audit)
        _write_json(out/'sanity.json',sanity)
        print('Pinned-model sanity passed: adapter/projection gradients, frozen base/bank, checkpoint round trip and exact initial-state restoration.',flush=True)
        if args.sanity_only:
            _write_json(out/'summary.json',{'status':'sanity_passed','full_training_optimizer_steps':0,'temporary_sanity_optimizer_steps':1})
            _write_json(out/'run.json',{'status':'sanity_passed','config':asdict(config),'provenance':provenance})
            print(f'Saved LoRA sanity checks: {out}',flush=True);return
        # Fresh optimizer: sanity moments and its temporary update are discarded.
        optimizer=optimizer_for(model);parameters=list(model.trainable_parameters())
        loader=DataLoader(d,batch_size=8,shuffle=True,drop_last=False,num_workers=0,collate_fn=batcher,generator=torch.Generator().manual_seed(42))
        closest=nearest_cosines(d)
        _write_json(out/'code_nearest_cosines.json',closest)
        _write_json(out/'run.json',{'status':'running','config':asdict(config),'provenance':provenance})
        best_score=None;best_epoch=None;previous=None;epoch_records=[];compute_seconds=0.
        load_and_sanity_wall=time.perf_counter()-load_started
        started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        for epoch in range(11):
            total_loss=0.;count=0
            if epoch:
                model.train();expected=[r for r in trace if r['epoch']==epoch]
                for index,batch in enumerate(loader):
                    verify_batch_order(batch['sample_ids'],expected[index]['sample_ids'])
                    torch.cuda.synchronize();step_started=time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    output=model(input_ids=batch['input_ids'].to('cuda'),attention_mask=batch['attention_mask'].to('cuda'))
                    loss=criterion(output,batch['target_indices']);loss.backward()
                    grads=gradient_audit(model)
                    norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
                    optimizer.step()
                    if not bool(torch.stack([torch.isfinite(p).all() for p in parameters]).all()):raise ValueError('Nonfinite trainable parameter')
                    torch.cuda.synchronize();seconds=time.perf_counter()-step_started;compute_seconds+=seconds;steps+=1
                    n=len(batch['sample_ids']);count+=n;total_loss+=float(loss.detach())*n
                    _append(out/'steps.jsonl',{'epoch':epoch,'step':index+1,'global_step':steps,'sample_ids':list(batch['sample_ids']),
                        'loss':float(loss.detach()),'gradient_norm_before_clip':float(norm),'gradient_groups':grads,
                        'optimizer_learning_rates':[g['lr'] for g in optimizer.param_groups],'compute_wall_seconds':seconds})
            training=enrich(score_training_retrieval(model,batcher,d,batch_size=8,detailed_scores=True),closest)
            validation,score=_validate(model,batcher,v,8)
            change=stability(previous,training['per_query']);previous=training['per_query']
            checkpoint=f'epoch_{epoch:04d}'
            save_lora_checkpoint(out/checkpoint,model,{'epoch':epoch,'global_steps':steps,'config':asdict(config),'provenance':provenance,'validation':validation,'train_loss':total_loss/count if count else None})
            _write_json(out/f'training_epoch_{epoch:04d}.json',training);_write_json(out/f'validation_epoch_{epoch:04d}.json',validation)
            row={'epoch':epoch,'global_steps':steps,'train_loss':total_loss/count if count else None,'synthetic':{k:x for k,x in training.items() if k!='per_query'},
                 'validation':{k:x for k,x in validation.items() if k!='per_task'},'stability':change}
            _append(out/'epochs.jsonl',row);epoch_records.append(row)
            if select_best(best_score,score):
                best_epoch,best_score=epoch,score
                _write_json(out/'best.json',{'epoch':epoch,'checkpoint':checkpoint,'selection_metric':'mrr_all','selection_score':score,'ties':'retain earliest including epoch0'})
            print(f'epoch {epoch}/10: synthetic MRR={training["overall"]["mrr"]:.6f}; Hit@1={training["overall"]["hit_at_k"]["1"]:.4f}; validation MRR={score:.6f}; best={best_epoch}',flush=True)
        if base_fingerprint(model)!=sanity['frozen_base_sha256']:raise ValueError('Frozen base parameters changed during full training')
        if criterion.candidate_vectors.grad is not None:raise ValueError('Code bank received gradients')
        model.parameter_audit();FrozenQueryDataset(args.train_bundle)
        if any(sha256(Path(f).read_bytes())!=h for f,h in hashes.items()):raise ValueError('Original artifact changed')
        cost={'load_and_sanity_wall_seconds':load_and_sanity_wall,'full_loop_wall_seconds':time.perf_counter()-started,
            'training_step_compute_wall_seconds':compute_seconds,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'gpu':torch.cuda.get_device_name(),
            'original_loop_wall_seconds':read(args.original_run/'summary.json')['wall_seconds'],
            'original_step_compute_wall_seconds':sum(r.get('wall_seconds',0.) for r in trace),
            'original_peak_gpu_memory_bytes':None,'comparison_limit':'Original loop lacked synthetic evaluation every epoch; total wall times differ in scope. LoRA step timing includes additional gradient audits; no matched historical peak-memory measurement exists.'}
        _write_json(out/'cost.json',cost)
        make_report(args,out,selected,best_epoch,epoch_records,cost)
        _write_json(out/'summary.json',{'status':'complete','epochs_completed':10,'global_steps':steps,'best_epoch':best_epoch,'best_checkpoint':f'epoch_{best_epoch:04d}',
            'best_score':best_score,'selection_metric':'mrr_all','frozen_base_unchanged':True,'original_inputs_unchanged':True,'total_trainable_parameters':audit['total_trainable_parameters']})
        _write_json(out/'run.json',{'status':'complete','config':asdict(config),'provenance':provenance})
        print(f'Saved controlled LoRA experiment: {out}',flush=True)
    except BaseException as error:
        _write_json(out/'run.json',{'status':'failed','error_type':type(error).__name__,'error':str(error),'global_steps':steps,'config':asdict(config),'provenance':provenance})
        raise


def validation_difference(before,after):
    a={r['instance_id']:r for r in before['per_task']}
    b={r['instance_id']:r for r in after['per_task']}
    if set(a)!=set(b):raise ValueError('Validation issue identities differ')
    return sorted([{'instance_id':key,'repository':a[key]['repository'],
        'rank_before':a[key]['first_positive_rank'],'rank_after':b[key]['first_positive_rank'],
        'rr_before':a[key]['reciprocal_rank'],'rr_after':b[key]['reciprocal_rank'],
        'contribution_to_all_mrr_change':(b[key]['reciprocal_rank']-a[key]['reciprocal_rank'])/len(a)}
        for key in a],key=lambda r:r['contribution_to_all_mrr_change'])


def make_report(args,out,original_meta,best_epoch,epochs,cost,*,report_dir=None):
    report_dir=out if report_dir is None else Path(report_dir)
    comparisons={};original_validation=original_meta['validation']
    for method,epoch,training,validation in (
        ('original_infonce',4,read(args.infonce_history/'infonce_training_epoch_0004.json'),original_validation),
        ('lora_infonce',best_epoch,read(out/f'training_epoch_{best_epoch:04d}.json'),read(out/f'validation_epoch_{best_epoch:04d}.json'))):
        comparisons[method]={'selected_epoch':epoch,'training':training['overall'],
                            'validation':{k:validation[k] for k in ('mrr_all','mrr_covered','hit_at_k')}}
    _write_json(report_dir/'comparison.json',comparisons)
    _write_json(report_dir/'selected_validation_changes.json',{'issues':validation_difference(original_validation,read(out/f'validation_epoch_{best_epoch:04d}.json'))})
    lines=['# Controlled LoRA + original InfoNCE experiment','','Selection uses original all-16 development MRR; earliest ties include epoch zero.','',
      '| Metric | Frozen Qwen3 | LoRA |','|---|---:|---:|']
    a,b=comparisons['original_infonce'],comparisons['lora_infonce']
    lines.append(f'| Selected epoch | 4 | {best_epoch} |')
    for k in ('1','5','10'):lines.append(f'| Synthetic Hit@{k} | {a["training"]["hit_at_k"][k]:.6f} | {b["training"]["hit_at_k"][k]:.6f} |')
    lines.append(f'| Synthetic MRR | {a["training"]["mrr"]:.6f} | {b["training"]["mrr"]:.6f} |')
    for k in ('1','5','10'):lines.append(f'| Development Hit@{k} | {a["validation"]["hit_at_k"][k]:.6f} | {b["validation"]["hit_at_k"][k]:.6f} |')
    for k in ('mrr_all','mrr_covered'):lines.append(f'| Development {k} | {a["validation"][k]:.6f} | {b["validation"][k]:.6f} |')
    nearest=read(out/'code_nearest_cosines.json');matched=[];previous_old=None;previous_new=None
    for e in range(11):
        old=enrich(read(args.infonce_history/f'infonce_training_epoch_{e:04d}.json'),nearest);new=read(out/f'training_epoch_{e:04d}.json')
        matched.append({'epoch':e,'infonce':{k:x for k,x in old.items() if k!='per_query'},'lora':{k:x for k,x in new.items() if k!='per_query'},
            'infonce_stability':stability(previous_old,old['per_query']),'lora_stability':stability(previous_new,new['per_query'])})
        previous_old=old['per_query'];previous_new=new['per_query']
    _write_json(report_dir/'matched_epochs.json',{'epochs':matched})
    lines+=['','## Matched epochs and full trajectory','','| Epoch | Frozen synthetic MRR | LoRA synthetic MRR | LoRA development MRR |','|---|---:|---:|---:|']
    for row,metrics in zip(matched,epochs):lines.append(f'| {row["epoch"]} | {row["infonce"]["overall"]["mrr"]:.6f} | {row["lora"]["overall"]["mrr"]:.6f} | {metrics["validation"]["mrr_all"]:.6f} |')
    fit=b['training']['mrr']>a['training']['mrr'];transfer=b['validation']['mrr_all']>a['validation']['mrr_all']
    text='Selected synthetic and development MRR improve: evidence for encoder adaptation in this configuration, not a general claim about LoRA.' if fit and transfer else 'Selected synthetic MRR improves without development improvement: adaptation helps fit but transfer remains unresolved.' if fit else 'This selected-checkpoint comparison does not demonstrate improved synthetic fit; inspect the matched epoch-ten result separately.'
    lines+=['','## Interpretation and limits','',text,'',
        'Use matched_epochs.json to inspect equal epoch ten, all type/repository metrics, target cosine/margins, near-identical code-neighbor strata and top-1/rank transitions. Never replace the selected checkpoint with the best synthetic epoch. Gradients use live Qwen forwards; no cached query embeddings are used.','',
        'Only adapters and projection update; sanity.json verifies base/bank freezing, gradient flow, zero-initialized adapter output identity, temporary optimizer-step restoration and checkpoint round trip. Frozen base weights are hashed again at completion. LoRA A gradients can be zero on the initial backward pass because B starts at zero; after the sanity step A/B/projection must all have nonzero aggregate gradients.','',
        'Development has only 16 issues, including one unmapped issue scoring zero in all-issue metrics, and three related Requests issues. Report per-issue trajectories and selection uncertainty; a small best-MRR gain is not proof of generalization or repaired bugs. Familiar and Rich evaluation groups are not loaded or scored. Labels remain approximate reference-edit mappings.','',
        'cost.json records GPU memory peaks, parameter count in provenance, training-step and total wall times. The original run did not evaluate synthetic retrieval each epoch and did not log peak GPU memory, so total time and historical memory comparisons are limited. No unsupported historical memory estimate is invented.','',
        'No rank/alpha/LR tuning, LoRA+hybrid experiment, architecture change or further run is launched. Report this single configuration, including negative or inconclusive outcomes.','']
    (report_dir/'report.md').write_text('\n'.join(lines)+'\n')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('original-run','train-bundle','validation-bundle','infonce-history','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--dry-run',action='store_true');mode.add_argument('--sanity-only',action='store_true')
    args=p.parse_args(argv)
    try:
        ready=prepare(args);versions=dependencies()
        if args.dry_run:
            print(json.dumps({'mode':'dry_run','training_queries':len(ready[4]),'candidate_functions':len(ready[4].targets),'validation_tasks':len(ready[5].tasks),
                'initialization':'exact original epoch_0000','protocol':PROTOCOL,'versions':versions,'input_sha256':ready[7],
                'encoder_loaded':False,'adapters_attached':False,'actual_trainable_count':'pending real-model GPU sanity','output_created':False},indent=2));return 0
        run(args,ready,versions)
    except (ValueError,OSError,RuntimeError,ImportError) as error:p.exit(1,f'Cannot run controlled LoRA: {error}\n')
    return 0

if __name__=='__main__':raise SystemExit(main())
