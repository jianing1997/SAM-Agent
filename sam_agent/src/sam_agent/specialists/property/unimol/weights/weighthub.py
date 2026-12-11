import os

from ..utils import logger

WEIGHT_DIR = os.environ.get('UNIMOL_WEIGHT_DIR', os.path.dirname(os.path.abspath(__file__)))

if 'UNIMOL_WEIGHT_DIR' in os.environ:
    logger.warning(f'Using custom weight directory from UNIMOL_WEIGHT_DIR: {WEIGHT_DIR}')


def weight_download(pretrain, save_path, local_dir_use_symlinks=True):
    """Require a locally supplied Uni-Mol resource."""
    if os.path.exists(os.path.join(save_path, pretrain)):
        logger.info(f'{pretrain} exists in {save_path}')
        return
    raise FileNotFoundError(
        f"Required Uni-Mol resource is missing: {os.path.join(save_path, pretrain)}. "
        "Download the released model package from Zenodo and set "
        "SAM_PROPERTY_ZENODO_DIR."
    )

def weight_download_v2(pretrain, save_path, local_dir_use_symlinks=True):
    return weight_download(pretrain, save_path, local_dir_use_symlinks)

# Download all the weights when this script is run
def download_all_weights(local_dir_use_symlinks=False):
    raise RuntimeError(
        "Automatic model download is disabled in the SAM-Agent release. "
        "Use the companion Zenodo package instead."
    )

if '__main__' == __name__:
    download_all_weights()
