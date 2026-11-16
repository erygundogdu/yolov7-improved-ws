import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import cv2

from detect_two_stage.dino_knn import ReferenceBank, bbox_crop, select_references


class DinoKnnTests(unittest.TestCase):
    def test_centroids_use_normalized_class_means_and_match_euclidean(self):
        bank = ReferenceBank([[1, 0], [.6, .8]], [[0, 1], [-.6, .8]], {})
        queries = np.array([[1., 0.], [0., 1.], [-1., 0.]])
        predictions = bank.predict(queries, k=999, method='centroid')
        expected = np.array([[.8, .4], [-.3, .9]])
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(bank.centroids, expected, atol=1e-6)
        squared_distances = ((queries[:, None, :] - bank.centroids[None, :, :]) ** 2).sum(axis=2)
        np.testing.assert_allclose(squared_distances, 2 - 2 * queries @ bank.centroids.T, atol=1e-6)
        self.assertEqual([label for label, _ in predictions],
                         ['yes' if row[0] < row[1] else 'no' for row in squared_distances])

    def test_centroid_ties_and_existing_bank(self):
        bank = ReferenceBank([[1, 0]], [[0, 1]], {})
        self.assertEqual(bank.predict([[1, 1]], method='centroid')[0][0], 'no')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bank.npz'
            bank.save(path)
            restored = ReferenceBank.load(path, {})
            self.assertEqual(restored.predict([[1, 0]], method='centroid'), [('yes', 1.)])
            self.assertEqual(restored.predict([[0, 1]], method='knn'), [('no', 1.)])
        with self.assertRaises(ValueError):
            ReferenceBank([[1, 0], [-1, 0]], [[0, 1]], {}).predict([[1, 0]], method='centroid')

    def test_nearest_neighbor_and_majority(self):
        bank = ReferenceBank([[1, 0], [.8, .2]], [[0, 1]], {})
        self.assertEqual(bank.predict([[3, 0], [0, 8]]), [('yes', 1.), ('no', 1.)])
        self.assertEqual(bank.predict([[0, 1]], 3)[0][0], 'yes')
        self.assertAlmostEqual(bank.predict([[0, 1]], 3)[0][1], 2 / 3)
        with self.assertRaises(ValueError):
            bank.predict([[1, 0]], 4)

    def test_ties(self):
        bank = ReferenceBank([[1, 0]], [[0, 1]], {})
        self.assertEqual(bank.predict([[.2, 1]], 2)[0][0], 'no')
        self.assertEqual(bank.predict([[1, 1]], 1)[0][0], 'no')
        self.assertEqual(bank.predict([[1, 1]], 2)[0][0], 'no')

    def test_bank_round_trip_and_metadata_mismatch(self):
        bank = ReferenceBank([[1, 0]], [[0, 1]], {'input_size': 112})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bank.npz'
            bank.save(path)
            restored = ReferenceBank.load(path, bank.metadata)
            self.assertEqual(restored.predict([[0, 1]])[0][0], 'no')
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(set(archive.files), {'T', 'NONT', 'metadata'})
            with self.assertRaises(ValueError):
                ReferenceBank.load(path, {'input_size': 224})

    def test_invalid_features(self):
        for invalid in ([[0, 0]], [[float('nan'), 1]], []):
            with self.assertRaises(ValueError):
                ReferenceBank(invalid, [[0, 1]], {})

    def test_bbox_rounding_and_clipping(self):
        image = np.arange(10 * 12 * 3).reshape(10, 12, 3)
        np.testing.assert_array_equal(bbox_crop(image, [-2, 1.2, 5.1, 20]), image[1:10, :6])
        with self.assertRaises(ValueError):
            bbox_crop(image, [15, 2, 20, 8])

    def test_selection_phases_and_disjoint_labels(self):
        callbacks = {}

        def set_callback(title, callback):
            callbacks['click'] = callback

        def wait_key(delay):
            count = callbacks.get('count', 0)
            callbacks['count'] = count + 1
            if count == 0:
                callbacks['click'](1, 30, 80, 0, None)
            else:
                callbacks['click'](1, 30, 80, 0, None)  # Cannot relabel T as NONT.
                callbacks['click'](1, 130, 80, 0, None)
            return 13

        with patch('cv2.namedWindow'), patch('cv2.setMouseCallback', side_effect=set_callback), \
                patch('cv2.imshow'), patch('cv2.waitKey', side_effect=wait_key), \
                patch('cv2.getWindowProperty', return_value=1), patch('cv2.destroyWindow'):
            labels = select_references(np.zeros((150, 200, 3), dtype=np.uint8),
                                       [[10, 60, 60, 120], [110, 60, 160, 120]])
        self.assertEqual(labels, {0: 'T', 1: 'NONT'})


if __name__ == '__main__':
    unittest.main()
