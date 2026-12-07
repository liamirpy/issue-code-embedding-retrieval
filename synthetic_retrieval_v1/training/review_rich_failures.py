"""Read-only Rich reference/mapping audit; optional review packets from saved predictions."""
import argparse,ast,json,tarfile
from collections import Counter
from pathlib import Path
import numpy as np
import yaml
from .dataset import sha256
from .prepare_evaluation import load_evaluation_bundle
from ..generation.prepare_context import read_library,canonical_function

NOTES={
 'rich_3006':('flattened_nested_identifier','Reference changes auto_rich_repr inside auto.do_replace. The supplied graph/vector uses the flattened name rich.repr.auto_rich_repr.'),
 'rich_3043':('module_html_template','Reference fixes HTML element order in the module-level CONSOLE_HTML_FORMAT string, outside any function.'),
 'rich_3067':('class_regex_data','Reference adds tilde to the class-level ReprHighlighter.highlights URL regex; no function owns that line.'),
 'rich_3105':('module_html_template','Reference sets CSS inheritance in the module-level CONSOLE_HTML_FORMAT string, outside any function.'),
 'rich_3278':('module_regex_data','Reference adds an escape-sequence alternative to the module-level re_ansi regex. _ansi_tokenize consumes it, but is not directly edited.'),
 'rich_3454':('class_regex_data','Reference adds @ to the class-level ReprHighlighter.highlights URL regex; no function owns that line.'),
 'rich_3472':('flattened_nested_identifier','Reference adds hasattr checking in traverse._traverse. The supplied graph/vector uses the flattened name rich.pretty._traverse.'),
 'rich_4077':('new_method_absent_before_fix','Reference introduces FileProxy.isatty, absent from the original snapshot/candidate bank; insertion is between existing definitions rather than inside one.')}


def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def snapshot_text(archive,path):
    with tarfile.open(archive) as tar:
        matches=[m for m in tar.getmembers() if m.isfile() and (m.name==path or m.name.endswith('/'+path))]
        if len(matches)!=1:raise ValueError('Ambiguous/missing snapshot file: '+path)
        return tar.extractfile(matches[0]).read().decode('utf-8')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,default=Path('synthetic_retrieval_v1/data/evaluation_sets/real_issue_split_v001/unseen_evaluation'))
    p.add_argument('--tasks',type=Path,default=Path('data/gemma-4-developer-agent/files/tasks.jsonl'))
    p.add_argument('--predictions',type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args(argv);out=a.output_dir
    if out.exists():raise ValueError('Fresh audit output required')
    if out.resolve().is_relative_to(a.bundle.resolve()) or out.resolve().is_relative_to(a.tasks.parent.resolve()):raise ValueError('Audit output overlaps immutable data')
    bundle=load_evaluation_bundle(a.bundle,partition='unseen_evaluation')
    records={r['instance_id']:r for r in map(json.loads,(a.bundle/'evaluation.jsonl').read_text().splitlines())}
    task_bytes=a.tasks.read_bytes()
    if sha256(task_bytes)!=yaml.safe_load((a.bundle/'split.yaml').read_text())['tasks_sha256']:raise ValueError('Original task file differs from fixed split')
    tasks={r['instance_id']:r for r in map(json.loads,task_bytes.splitlines()) if r['instance_id'] in records}
    assert len(records)==48 and sum(bool(r['positive_function_ids']) for r in records.values())==40
    hashes={str(a.tasks):sha256(task_bytes)}
    for file in a.bundle.rglob('*'):
        if file.is_file():hashes[str(file)]=sha256(file.read_bytes())
    audits=[]
    for tid,r in records.items():
        if r['positive_function_ids']:continue
        t=tasks[tid];assert t['base_commit']==r['base_commit']
        for name,digest in r['input_sha256'].items():
            if sha256(Path(name).read_bytes())!=digest:raise ValueError('Pinned input changed: '+name)
            hashes[name]=digest
        paths={kind:next(Path(name) for name in r['input_sha256'] if '/'+kind+'/' in name) for kind in ('snapshots','graphs','embeddings')}
        _,definitions,_,_=read_library(paths['snapshots'],'rich')
        graph=json.loads(paths['graphs'].read_text());aliases=[]
        with np.load(paths['embeddings'],allow_pickle=False) as archive:
            for region in r['mapping_audit']['regions']:
                for function in region.get('functions_without_candidate',[]):
                    values=definitions[function];assert len(values)==1
                    canonical=canonical_function(values[0].node)
                    source_matches=[name for name,defs in definitions.items() for definition in defs if canonical_function(definition.node)==canonical]
                    graph_matches=[]
                    for node in graph['nodes']:
                        try:body=ast.parse(node.get('text','')).body
                        except (SyntaxError,TypeError):continue
                        if len(body)==1 and isinstance(body[0],(ast.FunctionDef,ast.AsyncFunctionDef)) and canonical_function(body[0])==canonical:
                            graph_matches.append(node['id'])
                    for key in graph_matches:
                        aliases.append({'source_function_id':function,'supplier_graph_id':key,'supplier_embedding_key_present':key in archive.files,
                            'source_ast_match_count':len(source_matches),'graph_ast_match_count':len(graph_matches),'canonical_ast_equal':True,
                            'vector_valid_256d_float32':key in archive.files and archive[key].shape==(256,) and archive[key].dtype==np.float32 and bool(np.isfinite(archive[key]).all()) and float(np.linalg.norm(archive[key].astype(np.float64)))>0,
                            'vector_sha256':sha256(archive[key].tobytes()) if key in archive.files else None,
                            'official_candidate_present':key in [c['function_id'] for c in r['candidates']],
                            'source':values[0].packet()['source']})
        excerpts=[]
        for path in sorted({region['file'] for region in r['mapping_audit']['regions']}):
            text=snapshot_text(paths['snapshots'],path);lines=text.splitlines()
            regions=[region for region in r['mapping_audit']['regions'] if region['file']==path]
            lo=max(1,min(x['start_line'] for x in regions)-12);hi=min(len(lines),max(x['end_line'] for x in regions)+12)
            excerpts.append({'file':path,'source_sha256':sha256(text.encode()),'first_line':lo,'last_line':hi,'lines':[f'{i}: {lines[i-1]}' for i in range(lo,hi+1)]})
        category,note=NOTES[tid]
        audits.append({'instance_id':tid,'base_commit':r['base_commit'],'category':category,'assessment':note,
            'official_positive_ids':r['positive_function_ids'],'official_candidate_count':len(r['candidates']),
            'issue':t['problem_statement'],'reference_patch':t['patch'],'original_mapping_regions':r['mapping_audit']['regions'],
            'verified_aliases':aliases,'snapshot_excerpts':excerpts,'label_or_bank_changes':False})
    out.mkdir(parents=True)
    write(out/'unmapped_audit.json',audits)
    categories=dict(Counter(r['category'] for r in audits))
    lines=['# Rich unmapped-label audit — stage 1','','Eight of 48 issues have no official mapped positive under the frozen function-only evaluation. This audit does not change labels, candidate banks or scores.','',
        '**Finding:** two cases are genuine source-to-supplier-ID alignment defects: vectors exist under flattened nested-function names and match source ASTs in the exact pinned snapshots. Five cases change module/class data outside any function; one introduces a new method absent before the fix.','',
        '| Issue | Category | Source-supported explanation |','|---|---|---|']
    for r in sorted(audits,key=lambda x:x['instance_id']):lines.append(f"| {r['instance_id']} | {r['category']} | {r['assessment']} |")
    lines+=['','## Verified supplier aliases','','| Issue | Source identity | Supplier graph/vector identity | Unique source/graph match |','|---|---|---|---|']
    for r in audits:
        for alias in r['verified_aliases']:
            assert alias['supplier_embedding_key_present'] and alias['vector_valid_256d_float32']
            lines.append(f"| {r['instance_id']} | {alias['source_function_id']} | {alias['supplier_graph_id']} | {alias['source_ast_match_count']} / {alias['graph_ast_match_count']} |")
    lines+=['','The two flattened-ID matches explain missing candidates, not model retrieval success. No query was rescored and no additional hit is claimed. Any future normalization repair needs a separately versioned candidate/label protocol; comparing changed-bank results with old scores must disclose that evaluation changed.','',
        'For module/class data and new-method cases, a useful file/class/parent-function suggestion may still aid a developer, but that is a different localization target from the current exact changed-function labels. These six cases do not imply a broken vector file or retrieval failure.','',
        '## Per-case evidence','']
    for r in sorted(audits,key=lambda x:x['instance_id']):
        lines += [f"### {r['instance_id']}",'',r['issue'],'','```diff',r['reference_patch'],'```','']
        for e in r['snapshot_excerpts']:lines+=['```python',*e['lines'],'```','']
    write(out/'status.json',{'stage':'mapping_review_complete','unmapped_issues':8,'mapped_issues':40,'categories':categories,
        'ten_issue_prediction_review':'pending saved original predictions' if a.predictions is None else 'predictions supplied',
        'no_new_inference':True,'no_training':True,'labels_and_banks_unchanged':True})
    (out/'mapping_report.md').write_text('\n'.join(lines)+'\n')
    if a.predictions:
        predictions=json.loads(a.predictions.read_text());hashes[str(a.predictions)]=sha256(a.predictions.read_bytes())
        if predictions['partition']!='unseen_evaluation' or predictions['evaluation_manifest_sha256']!=bundle.manifest_sha256:raise ValueError('Prediction partition/bundle differs')
        rows=predictions['per_task'];assert {r['instance_id'] for r in rows}==set(records)
        reconstructed=sum(1/r['first_positive_rank'] if r['first_positive_rank'] else 0. for r in rows)/len(rows)
        if abs(reconstructed-predictions['mrr_all'])>1e-12:raise ValueError('Saved MRR inconsistent with ranks')
        for r in rows:
            frozen=records[r['instance_id']]
            assert r['positive_function_ids']==frozen['positive_function_ids']
            assert r['candidate_count']==len(frozen['candidates'])
        write(out/'saved_predictions_verified.json',{'task_count':len(rows),'mrr_all':predictions['mrr_all'],'hit_at_k':predictions['hit_at_k'],'rows':rows})
    assert all(sha256(Path(name).read_bytes())==digest for name,digest in hashes.items())
    write(out/'integrity.json',{'input_sha256':hashes,'unchanged':True,'model_calls':0,'optimizer_steps':0,
        'scope':'post-hoc diagnostic on previously inspected Rich group, not a pristine test or tuning set'})
    print(json.dumps({'unmapped_cases':8,'categories':categories,'output':str(out),'prediction_review_pending':a.predictions is None},indent=2))

if __name__=='__main__':main()
