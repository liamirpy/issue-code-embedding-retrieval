"""Read-only synthetic retrieval for existing InfoNCE checkpoints, epochs 0–10."""
import argparse,json
from pathlib import Path
import torch
from .dataset import FrozenQueryDataset,sha256
from .evaluate import selected_checkpoint_settings
from .full_alignment import head_from_checkpoint,margins
from .checkpoint import load_projection_checkpoint
from .model import ProjectionQueryEncoder
from .tokenization import QueryBatchTokenizer
from .diagnose_training import score_training_retrieval
from .trainer import _write_json


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('original-run','train-bundle','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--dry-run',action='store_true');a=p.parse_args(argv)
    if a.output_dir.exists():raise ValueError('Fresh output required')
    for source in (a.original_run,a.train_bundle):
        if a.output_dir.resolve().is_relative_to(source.resolve()):raise ValueError('Output overlaps immutable inputs')
    settings,meta=selected_checkpoint_settings(a.original_run/'epoch_0004');d=FrozenQueryDataset(a.train_bundle)
    if sha256((a.train_bundle/'manifest.json').read_bytes())!=meta['provenance']['training_bundle_manifest_sha256']:raise ValueError('Training manifest differs')
    hashes={}
    for e in range(11):
        path=a.original_run/f'epoch_{e:04d}';_,m=head_from_checkpoint(path,settings['revision'])
        if m['epoch']!=e:raise ValueError('Wrong checkpoint epoch')
        for file in ('manifest.json','projection.safetensors'):hashes[str(path/file)]=sha256((path/file).read_bytes())
    if a.dry_run:
        print(json.dumps({'mode':'dry_run','queries':len(d),'checkpoints':11,'encoder_loaded':False,'optimizer_steps':0,'output_created':False},indent=2));return
    if not torch.cuda.is_available():raise ValueError('Use existing GPU environment for frozen Qwen inference')
    batcher=QueryBatchTokenizer.from_pretrained(revision=settings['revision'],max_length=settings['max_length'],instruction=settings['instruction'],local_files_only=True)
    model=ProjectionQueryEncoder.from_pretrained(revision=settings['revision'],device='cuda',dtype=torch.bfloat16,local_files_only=True)
    a.output_dir.mkdir(parents=True)
    for e in range(11):
        load_projection_checkpoint(a.original_run/f'epoch_{e:04d}',model)
        result=score_training_retrieval(model,batcher,d,batch_size=settings['batch_size'],detailed_scores=True)
        result['overall'].update(margins(result['per_query']))
        _write_json(a.output_dir/f'infonce_training_epoch_{e:04d}.json',result)
        print(f'InfoNCE epoch {e}: synthetic MRR={result["overall"]["mrr"]:.6f}',flush=True)
    assert all(sha256(Path(path).read_bytes())==digest for path,digest in hashes.items())
    FrozenQueryDataset(a.train_bundle)
    _write_json(a.output_dir/'summary.json',{'status':'complete','epochs_scored':11,'optimizer_steps':0,'original_checkpoint_hashes':hashes,'unchanged':True,'scope':'synthetic queries only; no real issue groups loaded'})
    print(f'Saved read-only predictions: {a.output_dir}',flush=True)

if __name__=='__main__':main()
