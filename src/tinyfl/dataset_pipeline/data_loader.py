import os

import numpy as np
import pandas as pd

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.tinyfl import constants
from src.tinyfl.sota.dataset_pipeline.data_preparation import DataPreparation

SRC_IP = "src_ip"
SHA256 = "sha256"
BINARY_INFORMATION = "binary_information"
EVENT_TYPE = "event_type"

class DatasetLoader:
    def __init__(self) -> None:

        self.preparation = DataPreparation()

    def create_loader(self, X_train: np.ndarray, X_val: np.ndarray, baseline: bool = False) -> tuple[DataLoader, DataLoader]:
        trainloader = DataLoader(
            TensorDataset(torch.FloatTensor(X_train)),
            batch_size=64,
            shuffle=True
        )

        validaton_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_val)),
            batch_size=64,
            shuffle=baseline
        )

        return trainloader, validaton_loader
        
    def load_binary_info_by_src_ip(self, connection_file: str, binary_info_file: str, malicious_format: bool) -> dict:

        if not os.path.exists(connection_file) or not os.path.exists(binary_info_file):
            return {}

        conn = pd.read_csv(connection_file)
        info = pd.read_csv(binary_info_file)

        if malicious_format:
            info = self.preparation.split_obfuscation(info)
        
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
                values[f"binfo_{c}"] = self.preparation.url_hash(row[c])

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
    def load_iotpot_info_test(self, file: str) -> np.ndarray:
        
        info = pd.read_csv(file)

        # Handle the combined/malformed obfuscation column if present.
        if any(c.startswith("obfuscation[") for c in info.columns):
            info = self.preparation.split_obfuscation(info)

        X = pd.DataFrame(0.0, index=info.index, columns=constants.FEATURES)
        X[EVENT_TYPE] = constants.EVENT_TYPES[BINARY_INFORMATION]

        for c in constants.BINFO_NUMERIC_COLS:
            X[f"binfo_{c}"] = pd.to_numeric(info[c], errors="coerce").fillna(0.0)

        for c in constants.BINFO_TEXT_COLS:
            X[f"binfo_{c}"] = info[c].apply(self.preparation.url_hash)

        return X[constants.FEATURES].to_numpy()