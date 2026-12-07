"""Recover the completed LoRA run's missing reports; never train or load Qwen."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import torch
from safetensors.torch import load
from .dataset import FrozenQueryDataset,sha256
from .evaluate import selected_checkpoint_settings
from .full_lora import make_report
from .trainer import _write_json

EXPECTED_TRAINING_SOURCE='a34cf5a2f314069a1119ba5815a5d58335e76cb9f2e47d568635d67678ddcb9a'


def read(path):return json.loads(Path(path).read_text())

def verify_checkpoint(path,epoch):
    m=read(path/'manifest.json');blob=(path/'trainable.safetensors').read_bytes()
    if m['kind']!='qwen_lora_projection_v1' or m['files']!={'trainable.safetensors':sha256(blob)}:raise ValueError('Checkpoint identity/hash differs')
    if m['metadata']['epoch']!=epoch or m['metadata']['global_steps']!=epoch*146:raise ValueError('Checkpoint epoch/step differs')
    state=load(blob)
    if set(state)!=set(m['parameter_audit']['trainable_names']):raise ValueError('Checkpoint trainable inventory differs')
    if sum(t.numel() for t in state.values())!=m['parameter_audit']['total_trainable_parameters']:raise ValueError('Trainable count differs')
    if not all(t.dtype==torch.float32 and bool(torch.isfinite(t).all()) for t in state.values()):raise ValueError('Invalid checkpoint tensor')
    return m


def repair(run,original,history,train_bundle):
    torch.set_num_threads(1)
    prior=read(run/'run.json')
    if (prior.get('status')!='failed' or prior.get('global_steps')!=1460
        or prior.get('error_type')!='ModuleNotFoundError'
        or 'synthetic_retrieval_v1.training.diagnose_full_alignment' not in prior.get('error','')):
        raise ValueError('This repair is restricted to the known report-only import failure after all 1460 updates')
    if prior['provenance']['source_sha256']['full_lora.py']!=EXPECTED_TRAINING_SOURCE:raise ValueError('Original training source differs from audited report-failure version')
    output=run/'report_repair_v1'
    if output.exists():raise ValueError('Repaired report already exists; do not overwrite')
    hashes={str(p):sha256(p.read_bytes()) for p in run.rglob('*') if p.is_file()}
    settings,metadata=selected_checkpoint_settings(original/'epoch_0004')
    dataset=FrozenQueryDataset(train_bundle);ids=[s.sample_id for s in dataset.samples]
    epochs=[json.loads(line) for line in (run/'epochs.jsonl').read_text().splitlines()]
    steps=[json.loads(line) for line in (run/'steps.jsonl').read_text().splitlines()]
    trace=[json.loads(line) for line in (original/'steps.jsonl').read_text().splitlines()]
    if [r['epoch'] for r in epochs]!=list(range(11)) or len(steps)!=1460:raise ValueError('Incomplete training logs')
    if len(trace)!=1460 or any(a['sample_ids']!=b['sample_ids'] for a,b in zip(steps,trace)):raise ValueError('Original batch order differs')
    if read(run/'sanity.json').get('status')!='passed':raise ValueError('Original sanity did not pass')
    for path,h in prior['provenance']['original_input_sha256'].items():
        # Production repair runs on the server, where recorded absolute input
        # paths still exist; do not guess/remap a changed reference bundle.
        if sha256(Path(path).read_bytes())!=h:raise ValueError('Original input changed: '+path)
    for e in range(11):
        m=verify_checkpoint(run/f'epoch_{e:04d}',e)
        if m['revision']!=settings['revision']:raise ValueError('Backbone revision differs')
        training=read(run/f'training_epoch_{e:04d}.json');validation=read(run/f'validation_epoch_{e:04d}.json')
        if [r['sample_id'] for r in training['per_query']]!=ids:raise ValueError('Prediction rows differ')
        if validation['task_count']!=16 or validation['mapped_task_count']!=15:raise ValueError('Validation denominator differs')
        if abs(sum(r['reciprocal_rank'] for r in validation['per_task'])/16-validation['mrr_all'])>1e-12:raise ValueError('Validation MRR inconsistent')
        if abs(validation['mrr_all']-epochs[e]['validation']['mrr_all'])>1e-12:raise ValueError('Epoch score differs')
    initial=load((run/'epoch_0000/trainable.safetensors').read_bytes())
    original_head=load((original/'epoch_0000/projection.safetensors').read_bytes())
    for name in ('projection.weight','projection.bias'):
        if not torch.equal(initial[name],original_head[name]):raise ValueError('Epoch-zero projection is not the original random head')
    cost=read(run/'cost.json')
    if cost['full_loop_wall_seconds']<=0:raise ValueError('Missing completed-loop timing')
    best=read(run/'best.json');selected=max(range(11),key=lambda e:(epochs[e]['validation']['mrr_all'],-e))
    if (best['epoch']!=selected or best['checkpoint']!=f'epoch_{selected:04d}'
        or best['selection_metric']!='mrr_all' or best['selection_score']!=epochs[selected]['validation']['mrr_all']):raise ValueError('Checkpoint selection differs')
    output.mkdir()
    args=SimpleNamespace(infonce_history=history)
    make_report(args,run,metadata,selected,epochs,cost,report_dir=output)
    for path,h in hashes.items():
        if sha256(Path(path).read_bytes())!=h:raise ValueError('Saved training artifact changed')
    _write_json(output/'summary.json',{'status':'complete','epochs_completed':10,'global_steps':1460,
        'best_epoch':selected,'best_checkpoint':f'epoch_{selected:04d}','best_score':best['selection_score'],
        'selection_metric':'mrr_all','training_was_not_rerun':True,'new_optimizer_steps':0,'new_encoder_inference_calls':0,
        'original_training_artifacts_unchanged':True,'original_report_error_preserved_in':'../run.json',
        'base_integrity_evidence':'Audited original source wrote cost.json only after full-training frozen-base and input-integrity checks; finalizer does not load or rehash a live Qwen model.'})
    _write_json(output/'integrity.json',{'original_training_file_sha256':hashes,'unchanged':True,'verified_adapter_projection_checkpoints':11})
    print(f'Report-only repair complete: {output}',flush=True)
    print(json.dumps(read(output/'comparison.json'),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job-id',required=True)
    p.add_argument('--runs-root',type=Path,default=Path('synthetic_retrieval_v1/results/lora_training'))
    p.add_argument('--original-run',type=Path,default=Path('synthetic_retrieval_v1/results/training_runs/slurm_637294_20261024T193932372128501_84950_17145'))
    p.add_argument('--infonce-history',type=Path,default=Path('synthetic_retrieval_v1/results/infonce_history/history_638636_20261025T170413868224821_78794'))
    p.add_argument('--train-bundle',type=Path,default=Path('synthetic_retrieval_v1/data/training_sets/full_inventory_v1_recovered_frozen'))
    a=p.parse_args()
    if not a.job_id.isdigit():raise ValueError('Numeric job ID required')
    matches=list(a.runs_root.glob(f'lora_{a.job_id}_*'))
    if len(matches)!=1:raise ValueError('Expected exactly one saved run for this job ID')
    repair(matches[0],a.original_run,a.infonce_history,a.train_bundle)

if __name__=='__main__':main()
