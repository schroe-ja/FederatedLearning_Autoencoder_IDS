import numpy as np
import pandas as pd

from src.tinyfl import constants
from src.tinyfl.sota.dataset_pipeline.data_loader import DatasetLoader
from src.tinyfl.sota.dataset_pipeline.data_preparation import DataPreparation

SRC_IP = "src_ip"
COUNT = "count"
URL = "url"
BINARY_INFORMATION = "binary_information"
COMMAND = "command"
LOGIN_ATTEMPT = "login_attempt"
EVENT_TYPE = "event_type"
LABEL = "label"

class DataFeatureBuilder:
    def __init__(self) -> None:
            
        self.data_loader = DataLoader()
        self.preparation = DataPreparation()

    def create_features(self, df: pd.DataFrame, is_malicious: bool) -> pd.DataFrame:

        df = df.copy()
        X = pd.DataFrame(
            0.0,
            index=df.index,
            columns=constants.FEATURES
        )
    
        raw_count = pd.to_numeric(df[COUNT], errors="coerce").fillna(0).clip(lower=0)
    
        X[COUNT] = np.log1p(raw_count)
        X[URL] = df[URL].apply(self.preparation.url_hash)

        if is_malicious:
            lookup = self.data_loader.load_binary_info_by_src_ip(
                constants.MALICIOUS_CONNECTION_FILE,
                constants.MALICIOUS_BINARY_INFO_FILE,
                malicious_format=True
            )
        else:
            lookup = self.data_loader.load_binary_info_by_src_ip(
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

            X[URL] = df[URL].apply(self.preparation.url_hash)

            return X

        if event_type == BINARY_INFORMATION:

            for c in constants.BINFO_NUMERIC_COLS:
                if c in df.columns:
                    X[f"binfo_{c}"] = pd.to_numeric(
                        df[c], errors="coerce"
                    ).fillna(0)

            for c in constants.BINFO_TEXT_COLS:
                if c in df.columns:
                    X[f"binfo_{c}"] = df[c].apply(self.preparation.url_hash)

            return X

        if event_type == COMMAND:

            X[COUNT] = np.log1p(
                pd.to_numeric(df[COUNT], errors="coerce").fillna(0)
            )

            X["command_hash"] = df[COMMAND].apply(self.preparation.url_hash)

            return X

        if event_type == LOGIN_ATTEMPT:

            X[COUNT] = np.log1p(pd.to_numeric(df[COUNT], errors="coerce").fillna(0))
            X["username_hash"] = df["username:password"].apply(self.preparation.url_hash)
            X["protocol_hash"] = df["protocol"].apply(self.preparation.url_hash)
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