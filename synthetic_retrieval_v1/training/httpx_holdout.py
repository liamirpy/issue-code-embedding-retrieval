"""Prepare fixed near-domain HTTPX repository holdout; no training/inference."""
from collections import Counter,defaultdict
import argparse
import json
from pathlib import Path
from .dataset import FrozenQueryDataset,sha256
from .synthetic_holdout import grouped_assignment,normalized_query

HTTPX='encode/httpx'
FAMILIAR=frozenset(('fastapi/fastapi','psf/requests'))
FAMILIAR_PARTS=('train','synthetic_dev','familiar_function_test')
PARTS=FAMILIAR_PARTS+('httpx_repository_test','embargo')
RATIOS=(.7,.15,.15)


def build_split(dataset):
    # Global components span all candidates, including no-query bridge entries.
    groups=grouped_assignment(dataset,seed=42)['target_group_ids']
    httpx_groups={groups[t.inventory_entry_id] for t in dataset.targets if t.repository==HTTPX}
    rows=defaultdict(list)
    for sample in dataset.samples:
        repo=dataset.targets[sample.target_index].repository
        if repo not in FAMILIAR|{HTTPX}:raise ValueError('Unexpected repository')
        if repo in FAMILIAR and groups[sample.inventory_entry_id] not in httpx_groups:
            rows[groups[sample.inventory_entry_id]].append(sample)
    eligible=[s for values in rows.values() for s in values]
    totals=Counter((dataset.targets[s.target_index].repository,s.query_type) for s in eligible)
    strata=sorted(totals);counts={p:Counter() for p in FAMILIAR_PARTS};sizes=Counter();assignment={}
    ordered=sorted(rows,key=lambda g:(-len(rows[g]),sha256(f'42:{g}'.encode())))
    for group in ordered:
        local=Counter((dataset.targets[s.target_index].repository,s.query_type) for s in rows[group]);n=len(rows[group])
        def delta(part):
            ratio=RATIOS[FAMILIAR_PARTS.index(part)];goal=ratio*len(eligible)
            cost=((sizes[part]+n-goal)**2-(sizes[part]-goal)**2)/(goal+1)
            for stratum in strata:
                q=ratio*totals[stratum];c=counts[part][stratum];inc=local[stratum]
                cost+=((c+inc-q)**2-(c-q)**2)/(q+1)
            return cost,sha256(f'42:{group}:{part}'.encode())
        part=min(FAMILIAR_PARTS,key=delta);assignment[group]=part;sizes[part]+=n;counts[part].update(local)
    partitions={p:[] for p in PARTS}
    for sample in dataset.samples:
        repo=dataset.targets[sample.target_index].repository;group=groups[sample.inventory_entry_id]
        part='httpx_repository_test' if repo==HTTPX else 'embargo' if group in httpx_groups else assignment[group]
        partitions[part].append(sample.sample_id)
    target_parts={}
    for t in dataset.targets:
        group=groups[t.inventory_entry_id]
        target_parts[t.inventory_entry_id]='httpx_repository_test' if t.repository==HTTPX else 'embargo' if group in httpx_groups else assignment.get(group,'candidate_only')
    optimizer=[i for i,t in enumerate(dataset.targets) if t.repository in FAMILIAR and groups[t.inventory_entry_id] not in httpx_groups]
    return {'schema_version':1,'split_id':'httpx_repository_holdout_v1','seed':42,
            'held_out_repository':HTTPX,'training_repositories':sorted(FAMILIAR),
            'familiar_ratios':dict(zip(FAMILIAR_PARTS,RATIOS)),
            'group_policy':'global connected source/AST clone proxies plus NFKC/casefold/whitespace exact query duplicates, including all no-query candidate bridges',
            'algorithm':'descending component size; seed-42 SHA ordering; greedy quota-normalized overall and repository-by-query-type count balancing',
            'partitions':partitions,'target_partitions':target_parts,'target_group_ids':groups,
            'optimizer_candidate_indices':optimizer,
            'evaluation_candidate_indices':{repo:[i for i,t in enumerate(dataset.targets) if t.repository==repo] for repo in sorted(FAMILIAR|{HTTPX})},
            'candidate_policy':{'vectors_modified':False,'global_target_indices_preserved':True,
                'optimizer':'Only familiar-repository candidates outside HTTPX-connected components; HTTPX is excluded from positives and negatives.',
                'familiar_dev_test':'Full unchanged bank of each query repository. Held-out familiar vectors may be training negatives: transductive function-association holdout.',
                'httpx_test':'Full unchanged HTTPX bank available only for evaluation. Unseen means absent from new alignment optimization, not proven absent from Qwen pretraining.'},
            'selection_policy':'synthetic_dev MRR only, earliest epoch on ties; evaluate both test partitions once after selection',
            'initialization_required':'fresh alignment from original epoch_0000 random projection; do not initialize from epoch4 or any head trained on HTTPX',
            'real_issues_used':False,'model_performance_used':False}


def validate_split(dataset,split):
    samples={s.sample_id:s for s in dataset.samples};flat=[sid for p in PARTS for sid in split['partitions'][p]]
    if len(flat)!=len(samples) or set(flat)!=set(samples):raise ValueError('Missing, duplicate or unknown samples')
    expected_groups=grouped_assignment(dataset,seed=42)['target_group_ids']
    if split['target_group_ids']!=expected_groups:raise ValueError('Incorrect global component identities')
    holdout_groups={expected_groups[t.inventory_entry_id] for t in dataset.targets if t.repository==HTTPX}
    seen_groups={};seen_targets={};seen_text={};direct_parts={}
    for part in PARTS:
        if part!='embargo' and not split['partitions'][part]:raise ValueError('Empty required partition')
        for sid in split['partitions'][part]:
            s=samples[sid];t=dataset.targets[s.target_index];group=expected_groups[s.inventory_entry_id]
            if split['target_partitions'][s.inventory_entry_id]!=part:raise ValueError('Target/query assignment differs')
            if part=='httpx_repository_test' and t.repository!=HTTPX:raise ValueError('Non-HTTPX query in repository test')
            if t.repository==HTTPX and part!='httpx_repository_test':raise ValueError('HTTPX query leaked')
            if part in FAMILIAR_PARTS and (t.repository not in FAMILIAR or group in holdout_groups):raise ValueError('Held-out clone/query group leaked into familiar partitions')
            if part=='embargo':
                if t.repository not in FAMILIAR or group not in holdout_groups:raise ValueError('Invalid embargo')
                continue
            for mapping,key in ((seen_groups,group),(seen_targets,s.inventory_entry_id),(seen_text,normalized_query(s.query))):
                if key in mapping and mapping[key]!=part:raise ValueError('Query/target/component leakage')
                mapping[key]=part
    for t in dataset.targets:
        part=split['target_partitions'][t.inventory_entry_id]
        if t.repository==HTTPX and part!='httpx_repository_test':raise ValueError('HTTPX candidate assignment changed')
        if t.repository in FAMILIAR and expected_groups[t.inventory_entry_id] in holdout_groups and part!='embargo':raise ValueError('Held-out connected candidate not embargoed')
        if part=='embargo':continue
        for group in t.code_review_group_ids:
            if group in direct_parts and direct_parts[group]!=part:raise ValueError('Direct clone crosses active partitions')
            direct_parts[group]=part
    expected_optimizer=[i for i,t in enumerate(dataset.targets) if t.repository in FAMILIAR and expected_groups[t.inventory_entry_id] not in holdout_groups]
    if split['optimizer_candidate_indices']!=expected_optimizer:raise ValueError('Invalid optimizer bank or held-out code-vector exposure')
    for part in ('train','synthetic_dev','familiar_function_test'):
        if not all(samples[sid].target_index in expected_optimizer for sid in split['partitions'][part]):raise ValueError('Familiar target not in optimizer candidate scope')
    expected_eval={repo:[i for i,t in enumerate(dataset.targets) if t.repository==repo] for repo in sorted(FAMILIAR|{HTTPX})}
    if split['evaluation_candidate_indices']!=expected_eval:raise ValueError('Evaluation bank changed')
    return True


def summary(dataset,split):
    lookup={s.sample_id:s for s in dataset.samples};result={}
    for part in PARTS:
        rows=[lookup[sid] for sid in split['partitions'][part]]
        result[part]={'queries':len(rows),'targets':len({s.inventory_entry_id for s in rows}),
                     'components':len({split['target_group_ids'][s.inventory_entry_id] for s in rows}),
                     'by_repository':dict(Counter(dataset.targets[s.target_index].repository for s in rows)),
                     'by_query_type':dict(Counter(s.query_type for s in rows))}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    output=args.output.resolve();bundle=args.bundle.resolve()
    if output.exists() or output.is_relative_to(bundle):raise ValueError('Choose a fresh output outside the frozen bundle')
    before={str(p.relative_to(bundle)):sha256(p.read_bytes()) for p in bundle.rglob('*') if p.is_file()}
    dataset=FrozenQueryDataset(bundle);split=build_split(dataset);validate_split(dataset,split)
    if split!=build_split(dataset):raise ValueError('Nondeterministic split')
    counts=summary(dataset,split)
    after={str(p.relative_to(bundle)):sha256(p.read_bytes()) for p in bundle.rglob('*') if p.is_file()}
    if before!=after:raise ValueError('Original bundle changed')
    output.mkdir(parents=True)
    blob=(json.dumps(split,indent=2)+'\n').encode();(output/'split.json').write_bytes(blob)
    manifest={'kind':'httpx_repository_holdout','schema_version':1,'files':{'split.json':sha256(blob)},
              'training_bundle_manifest_sha256':sha256((bundle/'manifest.json').read_bytes()),
              'source_sha256':sha256(Path(__file__).read_bytes()),
              'group_builder_sha256':sha256(Path(__file__).with_name('synthetic_holdout.py').read_bytes()),
              'summary':counts,'original_bundle_unchanged':True,'all_samples_assigned_once':True,
              'no_active_partition_target_clone_or_exact_query_overlap':True,
              'httpx_excluded_from_optimizer_candidates':True,
              'optimizer_candidates':len(split['optimizer_candidate_indices']),
              'evaluation_candidates_by_repository':{r:len(ids) for r,ids in split['evaluation_candidate_indices'].items()},
              'new_model_calls':0,'new_training_runs':0}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=['# Fixed HTTPX repository holdout — prepared, not trained','',
           'This split tests unseen-repository positive associations in a nearby HTTP domain. It does not prove a causal topic effect or that the frozen Qwen backbone never encountered these repositories during pretraining.','',
           '| Partition | Queries | Distinct targets | Connected components |','|---|---:|---:|---:|']
    for p,c in counts.items():lines.append(f"| {p} | {c['queries']} | {c['targets']} | {c['components']} |")
    lines+=['','## Protocol','',
            'All HTTPX queries are reserved for the repository test. Familiar-repository queries in any component touching an HTTPX candidate would be embargoed, including transitive no-query bridges; none are placed into development, training or the familiar-function test. Remaining FastAPI/Requests groups are balanced approximately 70/15/15 by query count and repository×query-type using fixed seed 42; no performance results are read.','',
            'Global groups use the existing source/AST clone proxies and normalized exact query duplicates, not just function names. Absence of recorded clone overlap does not establish absence of all semantic duplicates or paraphrases. Every original query is accounted for, including any embargo.','',
            f"Optimizer scope: {manifest['optimizer_candidates']} unchanged familiar-repository vectors; no HTTPX vector is an optimizer positive or negative. Familiar held-out vectors can appear as negatives, so their test measures unseen positive associations in a fixed catalog. Evaluation uses the unchanged per-repository banks: {manifest['evaluation_candidates_by_repository']}.",'',
            'A future trainer must explicitly honor optimizer_candidate_indices and preserve the original global target indices. Do not pass this split to the old three-way holdout trainer; it implements a different protocol. No trainer has been launched or changed here.','',
            'Use a fresh original epoch_0000 projection initialization, not the selected epoch-4 model: the previous full-data heads were already trained on HTTPX. Keep frozen Qwen, architecture, objective and seed prescribed. Select only on synthetic_dev MRR (earliest tie); score familiar_function_test and httpx_repository_test once after checkpoint selection. Do not tune using either test result.','',
            'Both test sets use the same existing synthetic generation styles; repository banks, target counts and difficulty still differ. Report official full-bank metrics first, then separately labeled size/coverage diagnostics. Poor training fit must be considered before attributing a gap solely to domain shift. There is only one real HTTPX issue, so it cannot replace this synthetic repository-level diagnostic. Rich is not part of this new split and no Rich queries are generated.','',
            '## Integrity','',
            'The frozen bundle loader validates payload/vector hashes and associations. The split is deterministic; membership, target indices, global clone/duplicate-text boundaries and candidate scopes are checked. Original bundle hashes before/after match. No original data, code vectors, active evaluation source or model weights are modified. No new model inference or training occurs.','',
            'JSON split membership is authoritative; query text and vectors remain in the original frozen bundle. Automatic synthetic acceptances remain provisional labels, not newly human-verified reports.']
    (output/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
