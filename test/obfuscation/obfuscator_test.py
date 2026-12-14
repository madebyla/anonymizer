import numpy as np
import tensorflow.compat.v1 as tf

from anonymizer.obfuscation import Obfuscator
from anonymizer.utils import Box


class TestObfuscator:
    @staticmethod
    def test_it_obfuscates_regions_gaussian():
        tf.reset_default_graph()
        obfuscator = Obfuscator(blur_method='gaussian')
        np.random.seed(42)  # to avoid flaky tests
        image = np.random.rand(128, 64, 3)  # height, width, channels
        boxes = [Box(y_min=0, x_min=10, y_max=20, x_max=30, score=0, kind=''),
                 Box(y_min=100, x_min=10, y_max=120, x_max=30, score=0, kind='')]

        # copy to make sure the input image does not change
        obfuscated_image = obfuscator.obfuscate(np.copy(image), boxes)

        assert obfuscated_image.shape == (128, 64, 3)
        assert not np.any(np.isclose(obfuscated_image[0:20, 10:30, :], image[0:20, 10:30, :]))
        assert not np.any(np.isclose(obfuscated_image[100:120, 10:30, :], image[100:120, 10:30, :]))
        assert np.all(np.isclose(obfuscated_image[30:90, :, :], image[30:90, :, :]))

    @staticmethod
    def test_it_obfuscates_regions_pixelate():
        tf.reset_default_graph()
        obfuscator = Obfuscator(blur_method='pixelate')
        np.random.seed(42)  # to avoid flaky tests
        image = np.random.rand(128, 64, 3)  # height, width, channels
        boxes = [Box(y_min=0, x_min=10, y_max=20, x_max=30, score=0, kind=''),
                 Box(y_min=100, x_min=10, y_max=120, x_max=30, score=0, kind='')]

        # copy to make sure the input image does not change
        obfuscated_image = obfuscator.obfuscate(np.copy(image), boxes)

        assert obfuscated_image.shape == (128, 64, 3)
        assert np.all(np.isclose(obfuscated_image[30:90, :, :], image[30:90, :, :]))
        # Check if the obfuscated regions are not equal to the original regions
        assert not np.array_equal(obfuscated_image[100:120, 10:30, :], image[100:120, 10:30, :])
        assert not np.array_equal(obfuscated_image[0:20, 10:30, :], image[0:20, 10:30, :])
        # Check if the obfuscated regions stay close to the original colors
        assert np.mean(np.abs(obfuscated_image[100:120, 10:30, :] - image[100:120, 10:30, :])) < 0.5
        assert np.mean(np.abs(obfuscated_image[0:20, 10:30, :] - image[0:20, 10:30, :])) < 0.5

    @staticmethod
    def test_it_rejects_unknown_blur_method():
        tf.reset_default_graph()
        try:
            Obfuscator(blur_method='unknown')
        except ValueError:
            return
        raise AssertionError('ValueError not raised')
