import torch


_STATE_DICT_KEYS = ('state_dict', 'model_state_dict')
_WRAPPER_PREFIXES = ('module.', 'model.', 'net.', 'network.', '_orig_mod.')


def extract_state_dict(checkpoint):
    """Return a plain ExDA state_dict from a Lightning checkpoint or a raw state_dict.

    Handles common state-dict wrappers and repeated prefixes introduced by Lightning,
    DDP, torch.compile, or a parent model container.
    """
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected a checkpoint dictionary, got {type(checkpoint).__name__}")

    state_dict = checkpoint
    for key in _STATE_DICT_KEYS:
        if key in checkpoint:
            state_dict = checkpoint[key]
            break
    if not isinstance(state_dict, dict):
        raise TypeError(f"Checkpoint state_dict must be a dictionary, got {type(state_dict).__name__}")

    cleaned = {}
    for k, v in state_dict.items():
        if not isinstance(k, str) or not torch.is_tensor(v):
            raise TypeError("The selected state_dict contains non-tensor entries")
        changed = True
        while changed:
            changed = False
            for prefix in _WRAPPER_PREFIXES:
                if k.startswith(prefix):
                    k = k[len(prefix):]
                    changed = True
                    break
        if k in cleaned:
            raise ValueError(f"Duplicate parameter key after prefix normalization: {k}")
        cleaned[k] = v
    return cleaned


def load_checkpoint_file(path):
    # Official Lightning checkpoints contain only allow-listed builtins and tensors.
    # Prefer the restricted loader so evaluating an untrusted file cannot execute code.
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:  # torch < 1.13 has no `weights_only` argument
        return torch.load(path, map_location='cpu')


def load_weights(model, path, strict=True):
    """Load ExDA weights from `path` (.ckpt from training or .pth from tools/convert_ckpt.py)."""
    state_dict = extract_state_dict(load_checkpoint_file(path))
    result = model.load_state_dict(state_dict, strict=strict)
    print(f"Loaded weights from {path} ({len(state_dict)} tensors)")
    return result
