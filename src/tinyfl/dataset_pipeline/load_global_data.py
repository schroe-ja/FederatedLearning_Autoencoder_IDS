import os

import pandas as pd

from src.tinyfl import constants
from src.tinyfl.sota.dataset_pipeline.data_feature_builder import DataFeatureBuilder
from src.tinyfl.sota.dataset_pipeline.data_preparation import DataPreparation
from src.tinyfl.sota.dataset_pipeline.data_splitting import DataSplitting

SRC_IP = "src_ip"
PHASE = "phase"
SCENARIO_GROUP = "scenario_group"
ATTACK_GROUP = "attack_group"
DISTRIBUTION = "distribution"
BINARY_INFORMATION = "binary_information"
COMMAND = "command"
LOGIN_ATTEMPT = "login_attempt"
LABEL = "label"

class GlobalDataLoader:
    def __init__(self) -> None:

        self.feature_builder = DataFeatureBuilder()
        self.preparation = DataPreparation()
        self.splitting = DataSplitting()

        self.commands_raw = pd.read_csv(constants.BENIGN_BINARY_COMMANDS_FILE)
        self.login_attempts_raw = pd.read_csv(constants.BENIGN_LOGIN_ATTEMPTS_FILE)
        self.binary_info_raw = pd.read_csv(constants.BENIGN_BINARY_INFO_FILE)
        self.mal_network_raw = pd.read_csv(constants.MALICIOUS_NETWORK_TRAFFIC_FILE)

    def load_global_data(self, baseline: bool = False) -> tuple:

        all_scenarios = sorted({
            scenario
            for scenarios in constants.DEVICE_SCENARIOS.values()
            for scenario in scenarios
        })

        benign_frames = []

        for scenario in all_scenarios:
            path = os.path.join(
                constants.SCENARIOS_DIR,
                scenario,
                "network_traffic.csv"
            )

            raw = pd.read_csv(path)

            features = self.feature_builder.create_features(
                raw,
                is_malicious=False
            ).drop(columns=[LABEL])

            features[SCENARIO_GROUP] = scenario
            features[PHASE] = BENIGN

            benign_frames.append(features)

        benign = pd.concat(benign_frames, ignore_index=True)

        mal_network = self.feature_builder.create_features(
            self.mal_network_raw,
            is_malicious=True,
        ).drop(columns=[LABEL])

        mal_network = self.preparation.add_metadata(
            mal_network, DISTRIBUTION
        )

        mal_network[ATTACK_GROUP] = (
            mal_network_raw[SRC_IP]
            .astype(str)
            .str.strip()
            .to_numpy()
        )

        mal_commands = self.feature_builder.create_event_features(
            pd.read_csv(constants.MALICIOUS_COMMANDS_FILE),
            COMMAND,
        )
        mal_commands = self.preparation.add_metadata(mal_commands, DISTRIBUTION)

        mal_logins = self.feature_builder.create_event_features(
            self.login_attempts_raw,
            LOGIN_ATTEMPT,
        )
        mal_logins = self.preparation.add_metadata(mal_logins, "scan")

        mal_binary = self.feature_builder.create_event_features(
            self.binary_info_raw,
            BINARY_INFORMATION,
        )
        mal_binary = self.preparation.add_metadata(mal_binary, DISTRIBUTION)

        commands = self.feature_builder.create_event_features(self.commands_raw, COMMAND)
        login_attempts = self.feature_builder.create_event_features(self.login_attempts_raw, LOGIN_ATTEMPT)
        binary_info = self.feature_builder.create_event_features(self.binary_info_raw, BINARY_INFORMATION)

        commands[SCENARIO_GROUP] = "benign_commands"
        commands[PHASE] = BENIGN

        login_attempts[SCENARIO_GROUP] = "benign_login_attempts"
        login_attempts[PHASE] = BENIGN

        binary_info[SCENARIO_GROUP] = "benign_binary_information"
        binary_info[PHASE] = BENIGN

        benign = pd.concat(
            [benign, commands, login_attempts, binary_info],
            ignore_index=True
        )

        malicious = pd.concat(
            [mal_network, mal_commands, mal_logins, mal_binary],
            ignore_index=True
        )

        if baseline:
            return self.splitting.build_baseline_splits(benign, malicious)[2:]

        return self.splitting.build_splits(benign, malicious)