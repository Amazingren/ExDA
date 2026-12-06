from net.exda import ExDA


def build_model(model_cfg):
    """Build ExDA from the `model` section of a config file."""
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


__all__ = ['ExDA', 'build_model']
