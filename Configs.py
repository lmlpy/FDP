import os
from pathlib import Path


# -----------------------------------------------------------------------------
# User settings
# Edit these values directly. Project paths are deliberately independent of
# environment variables and remain stable when commands are run elsewhere.
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / 'data'
CACHE_ROOT = PROJECT_ROOT / 'cache'
LOGS_ROOT = PROJECT_ROOT / 'logs'
ENCODER_WEIGHTS_ROOT = PROJECT_ROOT / 'encoder_weights'

DEFAULT_DATASET = 'mvtecad'          # mvtecad / mvtec3d / visa / realiad
DEFAULT_MODE = 'multi'               # multi / single / cross
DEFAULT_DEVICE = 'cuda:0'
DEFAULT_BATCH_SIZE = 2
DEFAULT_NUM_WORKERS = 8
DEFAULT_ALLOW_BACKBONE_DOWNLOAD = False
DEFAULT_SAVE_VISUALIZATION_SAMPLES = False
DEFAULT_NUM_VISUALIZATION_SAMPLES = 8


class Config:
    def __init__(
        self,
        dataset_name=None,
        mode=None,
        batch_size=None,
        project_root=None,
    ):
        # General settings
        if project_root is None:
            project_path = PROJECT_ROOT
            data_root = DATA_ROOT
            cache_root = CACHE_ROOT
            logs_root = LOGS_ROOT
            encoder_weights_root = ENCODER_WEIGHTS_ROOT
        else:
            project_path = Path(project_root).resolve()
            data_root = project_path / 'data'
            cache_root = project_path / 'cache'
            logs_root = project_path / 'logs'
            encoder_weights_root = project_path / 'encoder_weights'

        self.project_root = str(project_path)
        self.dataset_name = dataset_name or DEFAULT_DATASET
        self.mode = mode or DEFAULT_MODE
        if self.mode not in {'multi', 'cross', 'single'}:
            raise ValueError(f"Unsupported mode: {self.mode}")

        self.device = DEFAULT_DEVICE
        self.batch_size = DEFAULT_BATCH_SIZE if batch_size is None else batch_size
        self.num_workers = DEFAULT_NUM_WORKERS
        self.resize_size = 512
        self.crop_size = 448
        self.target_size = (32, 32)

        # Input data
        self.data_root = str(data_root / self.dataset_name)
        self.dtd_dir = str(data_root / 'dtd')
        self.foreground_dir = str(cache_root / self.dataset_name)
        self.data_name_list = self._list_categories(self.data_root)

        # Model weights supplied independently of a training run
        self.encoder_weights_root = str(encoder_weights_root)
        self.backbone_weight_root = str(encoder_weights_root)
        self.modelscope_cache_root = str(encoder_weights_root / 'modelscope')
        self.allow_backbone_download = DEFAULT_ALLOW_BACKBONE_DOWNLOAD

        # Outputs shared by every setting for the selected dataset
        self.logs_root = str(logs_root)
        self.dataset_output_root = str(logs_root / self.dataset_name)
        self.prototype_dir = str(Path(self.dataset_output_root) / 'prototype_banks')

        # Outputs belonging to one experiment setting
        self.run_root = str(Path(self.dataset_output_root) / self.mode)
        self.log_root = str(Path(self.run_root) / 'training')
        self.model_output_root = str(Path(self.run_root) / 'checkpoints')
        self.fdp_dir = str(Path(self.model_output_root) / 'fdp')
        self.seghead_dir = str(Path(self.model_output_root) / 'seghead')
        self.result_dir = str(Path(self.run_root) / 'results')
        self.save_result_path = str(Path(self.result_dir) / 'metrics.json')
        self.visualization_dir = str(Path(self.run_root) / 'samples')

        # Training and reconstruction hyperparameters
        self.k = 1024 * 8
        self.mk = self.k * len(self.data_name_list)
        self.best_fdp_name = '1000.pth'
        self.lossprint_step = 100
        self.lr_phase1 = 1e-4
        self.lr_phase2 = 5e-4
        self.max_step_phase1 = 1000
        self.max_step_phase2 = 5000
        self.gamma = 4
        self.L = 16
        self.dropout = 0.1
        self.num_heads = 8
        self.reconstruction_temperature = 0.0001
        self.fuse_residual_map = True
        self.save_visualization_samples = DEFAULT_SAVE_VISUALIZATION_SAMPLES
        self.num_visualization_samples = DEFAULT_NUM_VISUALIZATION_SAMPLES

        # Backbones
        self.pri_backbone_name = 'vit_small_patch16_dinov3.lvd1689m'
        #self.return_blocks_pri = [f"block{idx}" for idx in [3, 6, 9, 11]]
        self.return_blocks_pri = [f"block{idx}" for idx in [5, 6, 7, 8]]
        if self.dataset_name == 'visa': self.return_blocks_pri = [f"block{idx}" for idx in [3, 5, 7, 9]]
        elif self.dataset_name == 'mvtecad': self.return_blocks_pri = [f"block{idx}" for idx in [3, 6, 9, 11]]
        else: self.return_blocks_pri = [f"block{idx}" for idx in [5, 6, 7, 8]]
        self.aux_backbone_name = 'Resnet18'
        self.return_layers_aux = [f"layer{idx}" for idx in [1, 2]]

        # Feature dimensions
        if self.pri_backbone_name == 'vit_small_patch16_dinov3.lvd1689m':
            self.pri_dim = 384
            self.aux_dim = 384
        elif self.pri_backbone_name == 'vit_base_patch16_dinov3.lvd1689m':
            self.pri_dim = 768
            self.aux_dim = 768
        else:
            raise ValueError(f"Unsupported primary backbone: {self.pri_backbone_name}")
        self.cls_token_dim = self.pri_dim

        # Validation and scoring
        self.val_num = 1 if self.mode in {'multi', } else 50
        self.resize_mask = (256, 256)
        self.max_ratio = 0.01

        if self.reconstruction_temperature <= 0:
            raise ValueError('reconstruction_temperature must be positive')
        if self.num_visualization_samples < 0:
            raise ValueError('num_visualization_samples must be non-negative')

    @staticmethod
    def _list_categories(data_root):
        if not os.path.isdir(data_root):
            return []
        return sorted(
            name for name in os.listdir(data_root)
            if os.path.isdir(os.path.join(data_root, name, 'train', 'good'))
        )

    def prepare_output_dirs(self):
        for path in (
            self.prototype_dir,
            self.log_root,
            self.fdp_dir,
            self.seghead_dir,
            self.result_dir,
            self.visualization_dir,
        ):
            os.makedirs(path, exist_ok=True)

    def require_data(self):
        if not self.data_name_list:
            raise FileNotFoundError(
                f"No dataset categories found under '{self.data_root}'. "
                "Place the dataset there or edit DATA_ROOT in Configs.py "
                "(the resolved path is Config.data_root)."
            )
