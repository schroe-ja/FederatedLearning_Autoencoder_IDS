import os
import sys
import hashlib

from torch.utils.data import DataLoader
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, QuantileTransformer
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GroupShuffleSplit

from src.tinyfl import constants

SRC_IP = "src_ip"
SHA256 = "sha256"
COUNT = "count"
URL = "url"
PHASE = "phase"
SCENARIO_GROUP = "scenario_group"
DEVICE_GROUP = "device_group"
ATTACK_GROUP = "attack_group"
DISTRIBUTION = "distribution"
BINARY_INFORMATION = "binary_information"
COMMAND = "command"
LOGIN_ATTEMPT = "login_attempt"
EVENT_TYPE = "event_type"
LABEL = "label"

RANDOM_STATE = 42

class DatasetLoad:
    def __init__(self):
        self.commands_raw = pd.read_csv(constants.BENIGN_BINARY_COMMANDS_FILE)
        self.login_attempts_raw = pd.read_csv(constants.BENIGN_LOGIN_ATTEMPTS_FILE)
        self.binary_info_raw = pd.read_csv(constants.BENIGN_BINARY_INFO_FILE)
        self.mal_network_raw = pd.read_csv(constants.MALICIOUS_NETWORK_TRAFFIC_FILE)
    
    @staticmethod
    def _add_metadata(self, df: pd.DataFrame, phase: str, scenario=None, device=None) -> pd.DataFrame:
        df = df.copy()

        df[PHASE] = phase
        df[SCENARIO_GROUP] = scenario
        df[DEVICE_GROUP] = device

        return df

    @staticmethod
    def _url_hash(value: object) -> int:
        digest = hashlib.md5(str(value).encode("utf-8")).hexdigest()
        return int(digest[:8], 16) % 256
    
    @staticmethod
    def _split_obfuscation(info: pd.DataFrame) -> pd.DataFrame:

        combined_col = [c for c in info.columns if c.startswith("obfuscation[")]

        if not combined_col:
            raise ValueError("No matching obfuscation column")

        combined_col = combined_col[0]

        parts = info[combined_cols[0]].apply(
            lambda s: (str(s).split(",") + ["0"] * 4)[:4]
        )
        parts = info[combined_col].apply(_split)

        info["obfuscation_Size(Bytes)"] = parts.apply(lambda p: p[0])
        info["obfuscation_Strings"] = parts.apply(lambda p: p[1])
        info["obfuscation_Strings_per_kB"] = parts.apply(lambda p: p[2])
        info["obfuscation_Entropy"] = parts.apply(lambda p: p[3])
    
        return info

    @staticmethod
    def _create_loader(X_train, X_val):
        trainloader = DataLoader(
            TensorDataset(torch.FloatTensor(X_train)),
            batch_size=64,
            shuffle=True
        )

        validaton_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_val)),
            batch_size=64,
            shuffle=False
        )

        return trainloader, validaton_loader
        
    @staticmethod
    def _load_binary_info_by_src_ip(connection_file: str, binary_info_file: str, malicious_format: bool) -> dict:

        if not os.path.exists(connection_file) or not os.path.exists(binary_info_file):
            return {}

        conn = pd.read_csv(connection_file)
        info = pd.read_csv(binary_info_file)

        if malicious_format:
            info = _split_obfuscation(info)
        
        conn[SRC_IP] = conn[SRC_IP].astype(str).str.strip()
        conn[SHA256] = conn[SHA256].astype(str).str.strip().str.lower()

        info["filename"] = info["filename"].astype(str).str.strip().str.lower()

        per_sha = {}

        for _, row in info.iterrows():
            values = {}

            for c in constants.BINFO_NUMERIC_COLS:
                v = pd.to_numeric(row[c], errors="coerce")
                values[f"binfo_{c}"] = 0.0 if pd.isna(v) else float(v)

            for c in constants.BINFO_TEXT_COLS:
                values[f"binfo_{c}"] = DatasetLoad._url_hash(row[c])

            per_sha[row["filename"]] = values

        conn["binary_features"] = conn[SHA256].map(per_sha)

        conn = conn.dropna(subset=["binary_features"])

        lookup = {}

        for ip, group in conn.drop_duplicates(
            subset=[SRC_IP, SHA256]
        ).groupby(SRC_IP):

            binary_values = list(group["binary_features"])

            aggregated = {}

            for c in constants.BINFO_NUMERIC_COLS:
                col = f"binfo_{c}"
                values = np.array(
                    [b[col] for b in binary_values],
                    dtype=np.float32
                )
                aggregated[col] = float(np.mean(values))

            for c in constants.BINFO_TEXT_COLS:
                col = f"binfo_{c}"
                values = [b[col] for b in binary_values]

                # Temporary baseline: most frequent encoded value
                aggregated[col] = max(set(values), key=values.count)

            lookup[ip] = aggregated

        return lookup

    # Load IOTPOT
    def load_binary_info_test(self, file: str) -> np.ndarray:
        
        info = pd.read_csv(file)

        # Handle the combined/malformed obfuscation column if present.
        if malicious_format:
            info = _split_obfuscation(info)

        X = pd.DataFrame(0.0, index=info.index, columns=constants.FEATURES)
        X[EVENT_TYPE] = constants.EVENT_TYPES[BINARY_INFORMATION]

        for c in constants.BINFO_NUMERIC_COLS:
            X[f"binfo_{c}"] = pd.to_numeric(info[c], errors="coerce").fillna(0.0)

        for c in constants.BINFO_TEXT_COLS:
            X[f"binfo_{c}"] = info[c].apply(self._url_hash)

        return self.scale_features(X[constants.FEATURES].to_numpy())

    def create_features(self, df: pd.DataFrame, is_malicious: bool) -> pd.DataFrame:

        df = df.copy()
        X = pd.DataFrame(
            0.0,
            index=df.index,
            columns=constants.FEATURES
        )
    
        raw_count = pd.to_numeric(df[COUNT], errors="coerce").fillna(0).clip(lower=0)
    
        X[COUNT] = np.log1p(raw_count)
        X[URL] = df[URL].apply(self._url_hash)

        if is_malicious:
            lookup = self._load_binary_info_by_src_ip(
                constants.MALICIOUS_CONNECTION_FILE,
                constants.MALICIOUS_BINARY_INFO_FILE,
                malicious_format=True
            )
        else:
            lookup = self._load_binary_info_by_src_ip(
                constants.BENIGN_CONNECTION_FILE,
                constants.BENIGN_BINARY_INFO_FILE,
                malicious_format=False
            )

        binfo_cols = [
            f"binfo_{c}"
            for c in (
                constants.BINFO_NUMERIC_COLS
                + constants.BINFO_TEXT_COLS
            )
        ]
    
        src_ips = df[SRC_IP].astype(str).str.strip()
    
        for col in binfo_cols:
            X[col] = src_ips.map(
                lambda ip: lookup.get(ip, {}).get(col, 0.0)
            )
    
        X[EVENT_TYPE] = constants.EVENT_TYPES["network_traffic"]
        X[LABEL] = 1 if is_malicious else 0
    
        return X[constants.FEATURES + [LABEL]]

    def create_event_features(self, df: pd.DataFrame, event_type: str) -> pd.DataFrame:

        X = pd.DataFrame(
            0.0,
            index=df.index,
            columns=constants.FEATURES
        )

        X[EVENT_TYPE] = constants.EVENT_TYPES[event_type]

        if event_type == "network_traffic":

            X[COUNT] = np.log1p(
                pd.to_numeric(df[COUNT], errors="coerce").fillna(0)
            )

            X[URL] = df[URL].apply(self._url_hash)

            return X

        if event_type == BINARY_INFORMATION:

            for c in constants.BINFO_NUMERIC_COLS:
                if c in df.columns:
                    X[f"binfo_{c}"] = pd.to_numeric(
                        df[c], errors="coerce"
                    ).fillna(0)

            for c in constants.BINFO_TEXT_COLS:
                if c in df.columns:
                    X[f"binfo_{c}"] = df[c].apply(self._url_hash)

            return X

        if event_type == COMMAND:

            X[COUNT] = np.log1p(
                pd.to_numeric(df[COUNT], errors="coerce").fillna(0)
            )

            X["command_hash"] = df[COMMAND].apply(self._url_hash)

            return X

        if event_type == LOGIN_ATTEMPT:

            X[COUNT] = np.log1p(pd.to_numeric(df[COUNT], errors="coerce").fillna(0))
            X["username_hash"] = df["username:password"].apply(self._url_hash)
            X["protocol_hash"] = df["protocol"].apply(self._url_hash)
            X["successful"] = (
                df["successful"]
                .astype(str)
                .str.lower()
                .map({"true": 1.0, "false": 0.0})
                .fillna(0.0)
            )

            return X

        raise ValueError(f"Unknown event type: {event_type}")


    def scale_features(self, X: np.ndarray) -> np.ndarray:

        X = X.astype(np.float32).copy()
        idx = {name: i for i, name in enumerate(constants.FEATURES)}

        X[:,idx[COUNT]] = X[:,idx[COUNT]] / 20.0

        for col in [
            URL,
            "command_hash",
            "username_hash",
            "protocol_hash",
        ]:
            X[:, idx[col]] /= 255.0

        for c in constants.BINFO_TEXT_COLS:
            X[:,idx[f"binfo_{c}"]] /= 255.0  # hashed -> [0,255]
        for c in constants.BINFO_NUMERIC_COLS:
            col = idx[f"binfo_{c}"]
            X[:,col] = np.log1p(np.clip(X[:,col], 0, None)) / 20.0
        
        X[:, idx[EVENT_TYPE]] /= 4.0

        return X

    def partition(self, df: pd.DataFrame, partition_id: int, num_partitions: int) -> pd.DataFrame:

        shuffled = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
        shard_indices = np.array_split(np.arange(len(shuffled)), num_partitions)

        return shuffled.iloc[shard_indices[partition_id]].reset_index(drop=True)

    def _build_splits(self, benign: pd.DataFrame, malicious: pd.DataFrame) -> tuple:

        mal_train_parts = []
        mal_test_parts = []

        random_state = RANDOM_STATE

        benign = benign.copy().reset_index(drop=True)
        malicious = malicious.copy().reset_index(drop=True)

        if SCENARIO_GROUP not in benign.columns:
            raise ValueError("Benign data must contain scenario_group")

        benign_groups = benign[SCENARIO_GROUP].fillna("unknown").astype(str)

        if benign_groups.nunique() >= 2:
        
            held_out_scenarios = {"speaker_power"}

            benign_test = benign[
                benign[SCENARIO_GROUP].isin(held_out_scenarios)
            ].copy()

            benign_train = benign[
                ~benign[SCENARIO_GROUP].isin(held_out_scenarios)
            ].copy()

        else:
            if len(benign) < 2:
                raise ValueError("Not enough benign samples to split")

            benign_train, benign_test = train_test_split(
                benign,
                test_size=0.2,
                random_state=random_state
            )

        benign_train_ae, benign_val_ae = train_test_split(
            benign_train,
            test_size=0.2,
            random_state=random_state
        )

        benign_train_ae, benign_for_classifier = train_test_split(
            benign_train_ae,
            test_size=0.2,
            random_state=random_state
        )

        if PHASE not in malicious.columns:
            raise ValueError("Malicious data must contain phase")

        # split by source IP
        distribution = malicious[malicious[PHASE] == DISTRIBUTION].copy()

        # random-row split
        scan = malicious[malicious[PHASE] == "scan"].copy()

        # Distribution rows with a known source IP
        distribution_grouped = distribution[
            distribution[ATTACK_GROUP].notna()
        ].copy() if ATTACK_GROUP in distribution.columns else distribution.iloc[0:0].copy()

        # Distribution rows without source IP (commands/binary info)
        distribution_ungrouped = distribution.drop(index=distribution_grouped.index).copy()

        if not distribution_grouped.empty:
            groups = distribution_grouped[ATTACK_GROUP].astype(str)

            if groups.nunique() >= 2:
                splitter = GroupShuffleSplit(
                    n_splits=1,
                    test_size=0.2,
                    random_state=RANDOM_STATE
                )

                train_idx, test_idx = next(
                    splitter.split(
                        distribution_grouped,
                        groups=groups
                    )
                )

                mal_train_parts.append(
                    distribution_grouped.iloc[train_idx]
                )
                mal_test_parts.append(
                    distribution_grouped.iloc[test_idx]
                )
            else:
                raise ValueError(
                    "At least two source IPs are required "
                    "for distribution group splitting."
                )

        # Distribution events without source IP: random rows
        if len(distribution_ungrouped) >= 2:
            train, test = train_test_split(
                distribution_ungrouped,
                test_size=0.2,
                random_state=RANDOM_STATE
            )
            mal_train_parts.append(train)
            mal_test_parts.append(test)

        # random rows
        if len(scan) >= 2:
            train, test = train_test_split(
                scan,
                test_size=0.2,
                random_state=RANDOM_STATE
            )
            mal_train_parts.append(train)
            mal_test_parts.append(test)

        mal_train = pd.concat(
            mal_train_parts,
            ignore_index=True
        )

        mal_test = pd.concat(
            mal_test_parts,
            ignore_index=True
        )

        phase_malicious_test = mal_test[PHASE].to_numpy()

        train_ips = set(
            mal_train.loc[
                mal_train[PHASE].eq(DISTRIBUTION),
                ATTACK_GROUP
            ].dropna()
        )

        test_ips = set(
            mal_test.loc[
                mal_test[PHASE].eq(DISTRIBUTION),
                ATTACK_GROUP
            ].dropna()
        )

        X_train = self.scale_features(benign_train_ae[constants.FEATURES].to_numpy())
        X_Validation = self.scale_features(benign_val_ae[constants.FEATURES].to_numpy())
        X_train_classifier = self.scale_features(
            pd.concat(
                [benign_for_classifier, mal_train],
                ignore_index=True
            )[constants.FEATURES].to_numpy()
        )

        y_class = np.concatenate([
            np.zeros(len(benign_for_classifier), dtype=int),
            np.ones(len(mal_train), dtype=int)
        ])

        X_benign_test = self.scale_features(benign_test[constants.FEATURES].to_numpy())
        X_malicious_test = self.scale_features(mal_test[constants.FEATURES].to_numpy())

        if benign_groups.nunique() >= 2:
            assert set(
                benign_train[SCENARIO_GROUP]
            ).isdisjoint(
                set(benign_test[SCENARIO_GROUP])
            )

        train_ips = set(
            mal_train.loc[
                mal_train[PHASE].eq(DISTRIBUTION),
                ATTACK_GROUP
            ].dropna().astype(str)
        )

        test_ips = set(
            mal_test.loc[
                mal_test[PHASE].eq(DISTRIBUTION),
                ATTACK_GROUP
            ].dropna().astype(str)
        )

        return (
            X_benign_test,
            X_malicious_test,
            X_Validation,
            X_train_classifier,
            y_class,
            phase_malicious_test,
        )
    
    def build_client_ae_splits(self, benign: pd.DataFrame) -> tuple[DataLoader, DataLoader]:
        benign = benign.copy().reset_index(drop=True)

        benign_train, benign_val = train_test_split(benign, test_size=0.2, random_state=RANDOM_STATE)

        X_train = self.scale_features(benign_train[constants.FEATURES].to_numpy())
        X_val = self.scale_features(benign_val[constants.FEATURES].to_numpy())

        return _create_loader(X_train, X_val)

    def load_device_dataset(self, device_name: str) -> tuple[DataLoader, DataLoader]:

        benign_frames = []

        for scenario in constants.DEVICE_SCENARIOS[device_name]:

            csv_path = os.path.join(
                constants.SCENARIOS_DIR,
                scenario,
                "network_traffic.csv"
            )

            df = pd.read_csv(csv_path)
            features = self.create_features(df, is_malicious=False)

            features[SCENARIO_GROUP] = scenario
            features[DEVICE_GROUP] = device_name
            features[PHASE] = BENIGN

            benign_frames.append(features)

        benign = pd.concat(benign_frames, ignore_index=True)

        if device_name == "laptop":

            commands = self.create_event_features(self.commands_raw, COMMAND)
            login_attempts = self.create_event_features(self.login_attempts_raw, LOGIN_ATTEMPT)
            binary_info = self.create_event_features(self.binary_info_raw, BINARY_INFORMATION)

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

        return self.build_client_ae_splits(benign)

    def load_centralized_dataset(self) -> tuple:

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

            features = self.create_features(
                raw,
                is_malicious=False
            ).drop(columns=[LABEL])

            features[SCENARIO_GROUP] = scenario
            features[PHASE] = BENIGN

            benign_frames.append(features)

        benign = pd.concat(benign_frames, ignore_index=True)

        mal_network = self.create_features(
            self.mal_network_raw,
            is_malicious=True,
        ).drop(columns=[LABEL])

        mal_network = _add_metadata(
            mal_network, DISTRIBUTION
        )

        mal_network[ATTACK_GROUP] = (
            mal_network_raw[SRC_IP]
            .astype(str)
            .str.strip()
            .to_numpy()
        )

        mal_commands = self.create_event_features(
            pd.read_csv(constants.MALICIOUS_COMMANDS_FILE),
            COMMAND,
        )
        mal_commands = _add_metadata(mal_commands, DISTRIBUTION)

        mal_logins = self.create_event_features(
            self.login_attempts_raw,
            LOGIN_ATTEMPT,
        )
        mal_logins = _add_metadata(mal_logins, "scan")

        mal_binary = self.create_event_features(
            self.binary_info_raw,
            BINARY_INFORMATION,
        )
        mal_binary = _add_metadata(mal_binary, DISTRIBUTION)

        commands = self.create_event_features(self.commands_raw, COMMAND)
        login_attempts = self.create_event_features(self.login_attempts_raw, LOGIN_ATTEMPT)
        binary_info = self.create_event_features(self.binary_info_raw, BINARY_INFORMATION)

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

        return self._build_splits(benign, malicious)
