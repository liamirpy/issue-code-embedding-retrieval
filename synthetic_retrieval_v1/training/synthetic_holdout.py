"""Fixed synthetic train/dev/test groups; original frozen bundle is never rewritten."""
import argparse,json,unicodedata
from collections import Counter,defaultdict
from pathlib import Path
from .dataset import FrozenQueryDataset,sha256

PARTS=('train','synthetic_dev','synthetic_test')
RATIOS=(.7,.15,.15)


def normalized_query(text):return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())


def grouped_assignment(dataset,seed=42):
    parent=list(range(len(dataset.targets)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def join(a,b):parent[find(a)]=find(b)
    groups={}
    # Components span ALL bank entries, so a no-query candidate can still
    # connect two queried functions. Clone proxies are global, not repo-only.
    for i,target in enumerate(dataset.targets):
        for group in target.code_review_group_ids:
            if group in groups:join(i,groups[group])
            else:groups[group]=i
    queries={}
    for sample in dataset.samples:
        key=normalized_query(sample.query)
        if key in queries:join(sample.target_index,queries[key])
        else:queries[key]=sample.target_index
    members=defaultdict(list)
    for i,t in enumerate(dataset.targets):members[find(i)].append(t.inventory_entry_id)
    names={root:sha256(('\n'.join(sorted(ids))).encode()) for root,ids in members.items()}
    target_group={t.inventory_entry_id:names[find(i)] for i,t in enumerate(dataset.targets)}
    rows=defaultdict(list)
    for sample in dataset.samples:rows[target_group[sample.inventory_entry_id]].append(sample)
    strata=sorted({(dataset.targets[s.target_index].repository,s.query_type) for s in dataset.samples})
    totals=Counter((dataset.targets[s.target_index].repository,s.query_type) for s in dataset.samples)
    counts={p:Counter() for p in PARTS};sizes=Counter();assignment={}
    # Minimize quota-normalized squared query-count error, balancing both
    # overall size and repo×query-type strata. No retrieval scores are read.
    ordered=sorted(rows,key=lambda g:(-len(rows[g]),sha256(f'{seed}:{g}'.encode())))
    for group in ordered:
        local=Counter((dataset.targets[s.target_index].repository,s.query_type) for s in rows[group]);n=len(rows[group])
        def delta(part):
            ratio=RATIOS[PARTS.index(part)];goal=ratio*len(dataset.samples)
            cost=((sizes[part]+n-goal)**2-(sizes[part]-goal)**2)/(goal+1)
            for stratum in strata:
                q=ratio*totals[stratum];c=counts[part][stratum];inc=local[stratum]
                cost+=((c+inc-q)**2-(c-q)**2)/(q+1)
            return cost,sha256(f'{seed}:{group}:{part}'.encode())
        part=min(PARTS,key=delta);assignment[group]=part;sizes[part]+=n;counts[part].update(local)
    partitions={part:[s.sample_id for s in dataset.samples if assignment[target_group[s.inventory_entry_id]]==part] for part in PARTS}
    target_partitions={entry:assignment.get(group,'candidate_only') for entry,group in target_group.items()}
    return {'schema_version':1,'split_id':'synthetic_group_holdout_v1','seed':seed,'ratios':dict(zip(PARTS,RATIOS)),
        'algorithm':'descending group size, seeded SHA tie order; greedy quota-normalized squared overall and repo×type count error',
        'group_policy':'connected components of global direct source/AST clone-group IDs plus normalized exact query duplicates across all 782 targets',
        'query_normalization':'NFKC, casefold, whitespace collapse','partitions':partitions,
        'target_partitions':target_partitions,'target_group_ids':target_group,
        'candidate_policy':'all original candidates retained; held-out code vectors are visible as negatives, never positive-query associations'}


def validate_split(dataset,split):
    ids={s.sample_id:s for s in dataset.samples};flat=[sid for part in PARTS for sid in split['partitions'][part]]
    if len(flat)!=len(ids) or set(flat)!=set(ids):raise ValueError('Missing, repeated or unknown query IDs')
    seen_groups={};seen_targets={};seen_text={}
    for part in PARTS:
        if not split['partitions'][part]:raise ValueError('Empty partition')
        for sid in split['partitions'][part]:
            s=ids[sid];group=split['target_group_ids'][s.inventory_entry_id]
            for mapping,key in ((seen_groups,group),(seen_targets,s.inventory_entry_id),(seen_text,normalized_query(s.query))):
                if key in mapping and mapping[key]!=part:raise ValueError('Group/target/query leakage')
                mapping[key]=part
            if split['target_partitions'][s.inventory_entry_id]!=part:raise ValueError('Target assignment differs')
    # Independent direct-clone boundary check, including candidate-only bridges.
    group_part={}
    for t in dataset.targets:
        part=split['target_partitions'][t.inventory_entry_id]
        for group in t.code_review_group_ids:
            if group in group_part and group_part[group]!=part:raise ValueError('Direct clone crosses partitions')
            group_part[group]=part
    return True


def split_summary(dataset,split):
    samples={s.sample_id:s for s in dataset.samples};result={}
    for part in PARTS:
        rows=[samples[sid] for sid in split['partitions'][part]]
        result[part]={'query_count':len(rows),'distinct_targets':len({s.inventory_entry_id for s in rows}),
            'function_components':len({split['target_group_ids'][s.inventory_entry_id] for s in rows}),
            'by_query_type':dict(Counter(s.query_type for s in rows)),
            'by_repository':dict(Counter(dataset.targets[s.target_index].repository for s in rows))}
    return result


def load_split(bundle,split_dir):
    dataset=FrozenQueryDataset(bundle);split_dir=Path(split_dir);manifest=json.loads((split_dir/'manifest.json').read_text())
    blob=(split_dir/'split.json').read_bytes()
    if sha256(blob)!=manifest['files']['split.json'] or sha256((Path(bundle)/'manifest.json').read_bytes())!=manifest['training_bundle_manifest_sha256']:
        raise ValueError('Split or original bundle hash differs')
    split=json.loads(blob);validate_split(dataset,split)
    if split!=grouped_assignment(dataset,seed=42):raise ValueError('Split differs from fixed deterministic protocol')
    return dataset,split


class QuerySubset:
    """Keep original global target indices and full bank; select query rows only."""
    def __init__(self,dataset,ids):
        wanted=set(ids);self.indices=[i for i,s in enumerate(dataset.samples) if s.sample_id in wanted]
        if len(self.indices)!=len(ids):raise ValueError('Unknown/duplicate subset query ID')
        self.dataset=dataset;self.samples=[dataset.samples[i] for i in self.indices]
        self.targets=dataset.targets;self.candidate_vectors=dataset.candidate_vectors
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):return self.dataset[self.indices[i]]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train-bundle',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if a.output_dir.exists() or a.output_dir.resolve().is_relative_to(a.train_bundle.resolve()):raise ValueError('Fresh output outside original bundle required')
    d=FrozenQueryDataset(a.train_bundle);split=grouped_assignment(d);validate_split(d,split)
    a.output_dir.mkdir(parents=True)
    blob=(json.dumps(split,indent=2)+'\n').encode();(a.output_dir/'split.json').write_bytes(blob)
    manifest={'kind':'synthetic_group_holdout','schema_version':1,'training_bundle_manifest_sha256':sha256((a.train_bundle/'manifest.json').read_bytes()),
        'files':{'split.json':sha256(blob)},'source_sha256':sha256(Path(__file__).read_bytes()),'summary':split_summary(d,split),
        'leakage_checks':'all queries assigned once; no shared target, connected clone group or normalized exact text across partitions',
        'model_performance_used':False,'original_bundle_unchanged':True}
    (a.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
