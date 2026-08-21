import tempfile
import unittest
from pathlib import Path

from Configs import Config


class ConfigPathTests(unittest.TestCase):
    def test_category_discovery_ignores_non_dataset_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / 'data' / 'mvtecad' / 'bottle' / 'train' / 'good').mkdir(parents=True)
            (root / 'data' / 'mvtecad' / 'prototypes_bank').mkdir(parents=True)
            (root / 'data' / 'mvtecad' / 'notes').mkdir(parents=True)

            config = Config(dataset_name='mvtecad', project_root=root)

            self.assertEqual(config.data_name_list, ['bottle'])
            self.assertEqual(
                Path(config.prototype_dir),
                root / 'logs' / 'mvtecad' / 'prototype_banks',
            )

    def test_missing_dataset_is_lazy_and_has_clear_validation_error(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config(dataset_name='unit-test', project_root=directory)
            self.assertEqual(config.data_name_list, [])
            with self.assertRaisesRegex(FileNotFoundError, 'Config.data_root'):
                config.require_data()

    def test_paths_follow_the_central_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config = Config(dataset_name='visa', mode='cross', project_root=root)

            self.assertEqual(Path(config.data_root), root / 'data' / 'visa')
            self.assertEqual(Path(config.dtd_dir), root / 'data' / 'dtd')
            self.assertEqual(
                Path(config.foreground_dir),
                root / 'cache' / 'visa',
            )
            self.assertEqual(Path(config.backbone_weight_root), root / 'encoder_weights')
            self.assertEqual(Path(config.modelscope_cache_root), root / 'encoder_weights' / 'modelscope')
            self.assertEqual(
                Path(config.prototype_dir),
                root / 'logs' / 'visa' / 'prototype_banks',
            )
            self.assertEqual(
                Path(config.log_root),
                root / 'logs' / 'visa' / 'cross' / 'training',
            )
            self.assertEqual(
                Path(config.fdp_dir),
                root / 'logs' / 'visa' / 'cross' / 'checkpoints' / 'fdp',
            )
            self.assertEqual(
                Path(config.seghead_dir),
                root / 'logs' / 'visa' / 'cross' / 'checkpoints' / 'seghead',
            )
            self.assertEqual(
                Path(config.save_result_path),
                root / 'logs' / 'visa' / 'cross' / 'results' / 'metrics.json',
            )
            self.assertEqual(
                Path(config.visualization_dir),
                root / 'logs' / 'visa' / 'cross' / 'samples',
            )

            config.prepare_output_dirs()
            self.assertTrue(Path(config.prototype_dir).is_dir())
            self.assertTrue(Path(config.log_root).is_dir())
            self.assertTrue(Path(config.fdp_dir).is_dir())
            self.assertTrue(Path(config.seghead_dir).is_dir())
            self.assertTrue(Path(config.result_dir).is_dir())
            self.assertTrue(Path(config.visualization_dir).is_dir())


if __name__ == '__main__':
    unittest.main()
