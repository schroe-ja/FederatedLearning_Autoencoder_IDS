import os

import pandas as pd

from torch.utils.data import DataLoader

from src.tinyfl import constants
from src.tinyfl.sota.dataset_pipeline.data_feature_builder import DataFeatureBuilder
from src.tinyfl.sota.dataset_pipeline.data_splitting import DataSplitting

PHASE = "phase"
SCENARIO_GROUP = "scenario_group"
DEVICE_GROUP = "device_group"
BINARY_INFORMATION = "binary_information"
COMMAND = "command"
LOGIN_ATTEMPT = "login_attempt"

class DeviceDataLoader:
    def __init__(self) -> None:

        self.feature_builder = DataFeatureBuilder()
        self.splitting = DataSplitting()

        self.commands_raw = pd.read_csv(constants.BENIGN_BINARY_COMMANDS_FILE)
        self.login_attempts_raw = pd.read_csv(constants.BENIGN_LOGIN_ATTEMPTS_FILE)
        self.binary_info_raw = pd.read_csv(constants.BENIGN_BINARY_INFO_FILE)

    def load_device_data(self, device_name: str) -> tuple[DataLoader, DataLoader]:

        benign_frames = []

        for scenario in constants.DEVICE_SCENARIOS[device_name]:

            csv_path = os.path.join(
                constants.SCENARIOS_DIR,
                scenario,
                "network_traffic.csv"
            )

            df = pd.read_csv(csv_path)
            features = self.feature_builder.create_features(df, is_malicious=False)

            features[SCENARIO_GROUP] = scenario
            features[DEVICE_GROUP] = device_name
            features[PHASE] = BENIGN

            benign_frames.append(features)

        benign = pd.concat(benign_frames, ignore_index=True)

        if device_name == "laptop":

            commands = self.feature_builder.create_event_features(self.commands_raw, COMMAND)
            login_attempts = self.feature_builder.create_event_features(self.login_attempts_raw, LOGIN_ATTEMPT)
            binary_info = self.feature_builder.create_event_features(self.binary_info_raw, BINARY_INFORMATION)

            for event_df, event_name in [
                (commands, "commands"),
                (login_attempts, "login_attempts"),
                (binary_info, BINARY_INFORMATION),
            ]:
                event_df[SCENARIO_GROUP] = f"laptop_{event_name}"
                event_df[DEVICE_GROUP] = "laptop"
                event_df[PHASE] = BENIGN

            benign = pd.concat(
                [benign, commands, login_attempts, binary_info],
                ignore_index=True
            )

        return self.splitting.build_client_ae_splits(benign)