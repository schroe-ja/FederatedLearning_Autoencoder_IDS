import numpy as np

from torch.utils.data import DataLoader as TorchDataLoader

from src.tinyfl.sota.dataset_pipeline.data_loader import DataLoader
from src.tinyfl.sota.dataset_pipeline.data_feature_builder import DataFeatureBuilder
from src.tinyfl.sota.dataset_pipeline.load_device_data import DeviceDataLoader
from src.tinyfl.sota.dataset_pipeline.load_global_data import GlobalDataLoader

class DataManager:
    def load_global_data(self) -> tuple:
        return GlobalDataLoader().load_global_data()

    def load_device_data(self, device_name: str) -> tuple[TorchDataLoader, TorchDataLoader]:
        return DeviceDataLoader().load_device_data(device_name)

    def load_iotpot_data(self, file: str) -> np.ndarray:
        X = DataLoader().load_iotpot_info_test(file)
        
        return DataFeatureBuilder().scale_features(X)
    