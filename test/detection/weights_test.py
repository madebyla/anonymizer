import pytest

from anonymizer.detection import download_weights


class TestDownloadWeights:
    @staticmethod
    def test_it_raises_when_weights_are_missing(tmp_path):
        weights_directory = tmp_path / 'weights'

        with pytest.raises(FileNotFoundError):
            download_weights(download_directory=weights_directory, version='1.0.0')

    @staticmethod
    def test_it_accepts_existing_weights(tmp_path):
        weights_directory = tmp_path / 'weights'
        weights_directory.mkdir()
        (weights_directory / 'weights_face_v1.0.0.pb').touch()
        (weights_directory / 'weights_plate_v1.0.0.pb').touch()

        download_weights(download_directory=weights_directory, version='1.0.0')
