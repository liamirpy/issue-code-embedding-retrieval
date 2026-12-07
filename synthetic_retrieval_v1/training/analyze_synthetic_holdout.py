"""Saved-result audit for the grouped synthetic holdout; no model inference."""
import argparse,json,csv
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from .dataset import sha256
from .synthetic_holdout import load_split,PARTS,split_summary,validate_split
from .full_alignment import head_from_checkpoint
from .train_synthetic_holdout import filtered_batches
from .diagnose_full_alignment import aggregate


def read(path):return json.loads(Path(path).read_text())
def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def audit_partitions(dataset,split,steps):
    validate_split(dataset,split)
    allowed=set(split['partitions']['train'])
    if len(steps)!=1020:raise ValueError('Wrong optimizer step count')
    for epoch in range(1,11):
        rows=[r for r in steps if r['epoch']==epoch]
        ids=[sid for r in rows for sid in r['sample_ids']]
        if len(rows)!=102 or len(ids)!=815 or set(ids)!=allowed:raise ValueError('Gradient training used incorrect IDs')
        if len(set(ids))!=len(ids):raise ValueError('Repeated query in epoch')
    return {'all1020_updates_train_only':True,'each815_training_queries_once_per_epoch':True,
            'no_target_clone_or_exact_text_crossing':True,'dev_test_gradient_queries':0}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run-dir','train-bundle','split-dir','original-run','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args(argv);run=a.run_dir;out=a.output_dir
    if out.exists():raise ValueError('Fresh analysis directory required')
    sources=(run,a.train_bundle,a.split_dir,a.original_run)
    if any(out.resolve().is_relative_to(x.resolve()) for x in sources):raise ValueError('Output overlaps original input')
    hashes={str(f.resolve()):sha256(f.read_bytes()) for base in sources for f in base.rglob('*') if f.is_file()}
    dataset,split=load_split(a.train_bundle,a.split_dir)
    steps=[json.loads(x) for x in (run/'steps.jsonl').read_text().splitlines()]
    audit=audit_partitions(dataset,split,steps)
    original_trace=[json.loads(x) for x in (a.original_run/'steps.jsonl').read_text().splitlines()]
    for e in range(1,11):
        assert [r['sample_ids'] for r in steps if r['epoch']==e]==filtered_batches(original_trace,e,split['partitions']['train'])
    summary=read(run/'summary.json');selection=read(run/'selection_frozen.json');assert summary['status']=='complete'
    assert summary['synthetic_test_scored_once'] and not summary['real_development_for_selection']
    epochs=[json.loads(x) for x in (run/'epochs.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in epochs]==list(range(11))
    best=max(range(11),key=lambda e:(epochs[e]['synthetic_dev']['overall']['mrr'],-e))
    assert best==summary['best_epoch']==selection['best_epoch']==7
    assert selection['test_scores_seen'] is False and selection['real_scores_seen'] is False
    revision=read(run/'epoch_0000/manifest.json')['model']['revision']
    for e in range(11):
        _,meta=head_from_checkpoint(run/f'epoch_{e:04d}',revision)
        assert meta['epoch']==e and meta['global_steps']==102*e
        assert meta['selection_metric']=='synthetic_dev_exact_target_mrr'
    initial,_=head_from_checkpoint(run/'epoch_0000',revision);original,_=head_from_checkpoint(a.original_run/'epoch_0000',revision)
    assert all(torch.equal(x,y) for x,y in zip(initial.parameters(),original.parameters()))
    reports={}
    for part in PARTS:
        filename=f'train_epoch_{best:04d}.json' if part=='train' else f'synthetic_dev_epoch_{best:04d}.json' if part=='synthetic_dev' else 'synthetic_test_once.json'
        report=read(run/filename);assert report['partition']==part
        assert [r['sample_id'] for r in report['per_query']]==split['partitions'][part]
        calc=aggregate(report['per_query']);assert abs(calc['mrr']-report['overall']['mrr'])<1e-12
        for r in report['per_query']:
            assert abs(r['target_score']-r['best_competitor_score']-r['target_minus_best_competitor_margin'])<1e-12
        reports[part]=report
    real=read(run/'real_development_diagnostic_once.json');assert real['task_count']==16 and real['mapped_task_count']==15
    assert abs(sum(r['reciprocal_rank'] for r in real['per_task'])/16-real['mrr_all'])<1e-12
    target_sets={part:{r['inventory_entry_id'] for r in reports[part]['per_query']} for part in PARTS}
    def cohort(entry):return next((part for part,ids in target_sets.items() if entry in ids),'no_positive_query')
    prediction_cohorts={part:{'top1':dict(Counter(cohort(r['top_inventory_entry_ids'][0]) for r in report['per_query'])),
        'top10':dict(Counter(cohort(entry) for r in report['per_query'] for entry in r['top_inventory_entry_ids']))} for part,report in reports.items()}
    bank_cohorts=Counter(cohort(t.inventory_entry_id) for t in dataset.targets)
    curves=[{'epoch':r['epoch'],'online_train_loss':r['online_train_loss'],'train':r['train']['overall'],
             'synthetic_dev':r['synthetic_dev']['overall']} for r in epochs]
    out.mkdir(parents=True)
    breakdowns={part:{'overall':aggregate(report['per_query']),**{group:{k:aggregate([r for r in report['per_query'] if r[field]==k]) for k in sorted({r[field] for r in report['per_query']})} for field,group in (('query_type','by_query_type'),('repository','by_repository'))}} for part,report in reports.items()}
    write(out/'breakdowns.json',breakdowns);write(out/'curves.json',curves);write(out/'prediction_cohorts.json',{'bank_candidate_counts':dict(bank_cohorts),'query_predictions':prediction_cohorts})
    write(out/'per_query.json',[{'partition':part,**row} for part,report in reports.items() for row in report['per_query']])
    write(out/'real_development.json',real);write(out/'split_summary.json',split_summary(dataset,split))
    write(out/'comparison.json',read(run/'comparison.json'))
    for name,h in hashes.items():assert sha256(Path(name).read_bytes())==h
    write(out/'integrity.json',{'original_input_sha256':hashes,'unchanged':True,**audit,'filtered_original_order_verified':True,
       'checkpoint_payloads_verified':11,'original_epoch0_exact_match':True,'selected_epoch':best,
       'selection_rule':'synthetic_dev_mrr only; earliest tie','test_score_policy':'single planned post-selection call and file, verified against runner protocol; no local rescore',
       'new_model_inference_calls':0,'new_optimizer_steps':0})
    print(json.dumps({'selected_epoch':best,'split':split_summary(dataset,split),'audit':audit,'prediction_cohorts':prediction_cohorts['synthetic_test']},indent=2))

if __name__=='__main__':main()
