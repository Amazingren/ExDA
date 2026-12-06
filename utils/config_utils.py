import os

import yaml

DATA_ROOT_ENV = 'EXDA_DATA_ROOT'
DEFAULT_DATA_ROOT = './datasets'


def _expand(node):
    if isinstance(node, dict):
        return {k: _expand(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand(v) for v in node]
    if isinstance(node, str):
        return os.path.expandvars(node)
    return node


def load_config(path):
    """Load a YAML config and expand environment variables such as ${EXDA_DATA_ROOT}.

    ${EXDA_DATA_ROOT} defaults to ./datasets when it is not set.
    """
    os.environ.setdefault(DATA_ROOT_ENV, DEFAULT_DATA_ROOT)
    with open(path, 'r') as f:
        return _expand(yaml.safe_load(f))
