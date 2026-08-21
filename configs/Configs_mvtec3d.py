from Configs import Config as BaseConfig


class Config(BaseConfig):
    def __init__(self):
        super().__init__(dataset_name='mvtec3d', batch_size=2)
