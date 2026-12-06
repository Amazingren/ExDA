import torch


def extract_state_dict(checkpoint):
    """Return a plain ExDA state_dict from a Lightning checkpoint or a raw state_dict.

    Handles the `state_dict` wrapper and the `net.` / `module.` key prefixes added by
    the Lightning module and DDP.
    """
    state_dict = checkpoint.get('state_dict', checkpoint)
    cleaned = {}
    for k, v in state_dict.items():
        for prefix in ('module.', 'net.'):
            if k.startswith(prefix):
                k = k[len(prefix):]
        cleaned[k] = v
    return cleaned


def load_checkpoint_file(path):
    # Lightning checkpoints contain non-tensor objects, so weights_only must be off.
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:  # torch < 1.13 has no `weights_only` argument
        return torch.load(path, map_location='cpu')


def load_weights(model, path, strict=True):
    """Load ExDA weights from `path` (.ckpt from training or .pth from tools/convert_ckpt.py)."""
    state_dict = extract_state_dict(load_checkpoint_file(path))
    result = model.load_state_dict(state_dict, strict=strict)
    print(f"Loaded weights from {path} ({len(state_dict)} tensors)")
    return result
