from net.exda import ExDA


MODEL_VARIANTS = {
    'tiny': {
        'dim': 26,
        'num_blocks': [3, 5, 5, 7],
        'num_refinement_blocks': 3,
    },
    'small': {
        'dim': 32,
        'num_blocks': [4, 6, 6, 8],
        'num_refinement_blocks': 3,
    },
    'base': {
        'dim': 48,
        'num_blocks': [4, 6, 6, 8],
        'num_refinement_blocks': 4,
    },
}


def build_model(model_cfg, model_size=None):
    """Build ExDA from a config, optionally applying an official size preset."""
    model_cfg = dict(model_cfg)
    if model_size is not None:
        if model_size not in MODEL_VARIANTS:
            raise ValueError(f"Unknown model size: {model_size}. Choose from {tuple(MODEL_VARIANTS)}")
        model_cfg.update(MODEL_VARIANTS[model_size])

    return ExDA(
        inp_channels=model_cfg.get('inp_channels', 3),
        out_channels=model_cfg.get('out_channels', 3),
        dim=model_cfg['dim'],
        num_blocks=model_cfg['num_blocks'],
        num_refinement_blocks=model_cfg['num_refinement_blocks'],
        heads=model_cfg['heads'],
        ffn_expansion_factor=model_cfg['ffn_expansion_factor'],
        bias=model_cfg['bias'],
        LayerNorm_type=model_cfg['LayerNorm_type'],
    )


__all__ = ['ExDA', 'MODEL_VARIANTS', 'build_model']
