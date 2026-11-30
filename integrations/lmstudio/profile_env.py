"""Colibri setup v1 backend defaults, not arbitrary subprocess environment injection.

Source: g-damilano/colibri main c/setup_flow.py blob
298ad5c9a8fd491f7a61186e609183a3c98dc6e6: run_environment,
start_server, remember_split_dirs. Unknown defaults require explicit review.
"""
import os

ALLOWED_DEFAULTS = frozenset({
    'COLI_VULKAN', 'COLI_VK_SHADERS', 'VK_ICD_FILENAMES', 'VK_DRIVER_FILES',
    'COLI_NO_OMP_TUNE', 'OMP_NUM_THREADS', 'K3_DIRS',
})

def validate_defaults(defaults):
    if not isinstance(defaults, dict):
        raise ValueError('model env must be an object')
    for key, value in defaults.items():
        if key not in ALLOWED_DEFAULTS:
            raise ValueError('unsupported saved environment key; review the local profile')
        if not isinstance(value, str) or '\x00' in value:
            raise ValueError('invalid saved environment value')
    return dict(defaults)


def engine_environment(defaults):
    # Match native setup precedence: explicit operator environment wins.
    result=validate_defaults(defaults)
    result.update(os.environ)
    result['PYTHONUNBUFFERED']='1'
    return result
