from pathlib import Path

WEIGHTS_GDRIVE_IDS = {
    '1.0.0': {
        'face': '1CwChAYxJo3mON6rcvXsl82FMSKj82vxF',
        'plate': '1Fls9FYlQdRlLAtw-GVS_ie1oQUYmci9g'
    }
}


def get_weights_path(base_path, kind, version='1.0.0'):
    assert version in WEIGHTS_GDRIVE_IDS.keys(), f'Invalid weights version "{version}"'
    assert kind in WEIGHTS_GDRIVE_IDS[version].keys(), f'Invalid weights kind "{kind}"'

    return str(Path(base_path) / f'weights_{kind}_v{version}.pb')


def get_weights_url(kind, version='1.0.0'):
    return f'https://drive.google.com/file/d/{WEIGHTS_GDRIVE_IDS[version][kind]}'


def _check_single_model_weights(download_directory, kind, version):
    weights_path = get_weights_path(base_path=download_directory, kind=kind, version=version)
    if Path(weights_path).exists():
        return

    raise FileNotFoundError(
        f'Missing {kind} weights "{weights_path}". Automatic download has been removed: '
        f'download the file manually from {get_weights_url(kind, version)} and place it in "{download_directory}".')


def download_weights(download_directory, version='1.0.0'):
    """Checks that the weights are present in download_directory (they must be downloaded manually)."""
    for kind in ['face', 'plate']:
        _check_single_model_weights(download_directory=download_directory, kind=kind, version=version)
