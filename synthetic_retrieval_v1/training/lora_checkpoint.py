"""Exclusive portable checkpoints containing both adapter and affine tensors."""
import json
import torch
from pathlib import Path
from safetensors.torch import save,load
from .dataset import sha256
from .lora_model import LORA_CONFIG,trainable_state,restore_trainables


def save_lora_checkpoint(path,model,metadata):
    path=Path(path);state=trainable_state(model)
    if not state:raise ValueError('No trainable LoRA/projection tensors')
    if not all(bool(torch.isfinite(v).all()) for v in state.values()):raise ValueError('Nonfinite adapter/projection checkpoint tensor')
    # Validate metadata/weights before creating any checkpoint directory.
    payload=save(state)
    manifest={'kind':'qwen_lora_projection_v1','revision':model.revision,'lora_config':LORA_CONFIG,
              'parameter_audit':model.parameter_audit(),'files':{'trainable.safetensors':sha256(payload)},'metadata':metadata}
    encoded=(json.dumps(manifest,indent=2,allow_nan=False)+'\n').encode()
    path.parent.mkdir(parents=True,exist_ok=True);path.mkdir(mode=0o700)
    # Reservation refuses existing directories. Manifest is written last;
    # readers reject missing manifest or corrupted payload, never accept partial state.
    with (path/'trainable.safetensors').open('xb') as f:f.write(payload)
    with (path/'manifest.json').open('xb') as f:f.write(encoded)
    return path

def load_lora_checkpoint(path,model):
    path=Path(path)
    if path.is_symlink() or any((path/n).is_symlink() for n in ('manifest.json','trainable.safetensors')):raise ValueError('Linked checkpoint refused')
    m=json.loads((path/'manifest.json').read_text());blob=(path/'trainable.safetensors').read_bytes()
    if m['kind']!='qwen_lora_projection_v1' or m['revision']!=model.revision or m['lora_config']!=LORA_CONFIG:raise ValueError('Checkpoint identity/config differs')
    if m['files']!={'trainable.safetensors':sha256(blob)}:raise ValueError('Checkpoint hash differs')
    if m['parameter_audit']!=model.parameter_audit():raise ValueError('Checkpoint model inventory differs')
    restore_trainables(model,load(blob));return m['metadata']
