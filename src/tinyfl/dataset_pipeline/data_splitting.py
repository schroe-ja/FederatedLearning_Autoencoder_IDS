import numpy as np
import pandas as pd

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split, GroupShuffleSplit

from src.tinyfl import constants

from src.tinyfl.sota.dataset_pipeline.data_feature_builder import DataFeatureBuilder
from src.tinyfl.sota.dataset_pipeline.data_loader import DatasetLoader

PHASE = "phase"
SCENARIO_GROUP = "scenario_group"
ATTACK_GROUP = "attack_group"
DISTRIBUTION = "distribution"

RANDOM_STATE = 42

class DataSplitting:
    def __init__(self) -> None:
        
        self.feature_builder = DataFeatureBuilder()
        self.data_loader = DatasetLoader()
    
    def build_splits(self, benign: pd.DataFrame, malicious: pd.DataFrame) -> tuple:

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

        X_train = self.feature_builder.scale_features(benign_train_ae[constants.FEATURES].to_numpy())
        X_Validation = self.feature_builder.scale_features(benign_val_ae[constants.FEATURES].to_numpy())
        X_train_classifier = self.feature_builder.scale_features(
            pd.concat(
                [benign_for_classifier, mal_train],
                ignore_index=True
            )[constants.FEATURES].to_numpy()
        )

        y_class = np.concatenate([
            np.zeros(len(benign_for_classifier), dtype=int),
            np.ones(len(mal_train), dtype=int)
        ])

        X_benign_test = self.feature_builder.scale_features(benign_test[constants.FEATURES].to_numpy())
        X_malicious_test = self.feature_builder.scale_features(mal_test[constants.FEATURES].to_numpy())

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

        X_train = self.feature_builder.scale_features(benign_train[constants.FEATURES].to_numpy())
        X_val = self.feature_builder.scale_features(benign_val[constants.FEATURES].to_numpy())

        return self.data_loader.create_loader(X_train, X_val)
    
    def build_baseline_splits(self, benign: pd.DataFrame, malicious: pd.DataFrame) -> tuple:

        benign_train, benign_test = train_test_split(
            benign,
            test_size=0.2,
            random_state=RANDOM_STATE
        )

        benign_train_ae, benign_val_ae = train_test_split(
            benign_train,
            test_size=0.2,
            random_state=RANDOM_STATE
        )

        benign_train_ae, benign_for_classifier = train_test_split(
            benign_train_ae,
            test_size=0.2,
            random_state=RANDOM_STATE
        )

        if len(malicious) >= 2:
            mal_train, mal_test = train_test_split(
                malicious,
                test_size=0.2,
                random_state=RANDOM_STATE
            )
        else:
            mal_train = malicious.copy()
            mal_test = malicious.iloc[0:0].copy()

        phase_malicious_test = mal_test[PHASE].to_numpy()

        X_train = self.feature_builder.scale_features(
            benign_train_ae[constants.FEATURES].to_numpy()
        )

        X_Validation = self.feature_builder.scale_features(
            benign_val_ae[constants.FEATURES].to_numpy()
        )

        X_train_classifier = self.feature_builder.scale_features(
            pd.concat(
                [benign_for_classifier, mal_train],
                ignore_index=True
            )[constants.FEATURES].to_numpy()
        )

        y_class = np.concatenate([
            np.zeros(len(benign_for_classifier), dtype=int),
            np.ones(len(mal_train), dtype=int)
        ])

        X_benign_test = self.feature_builder.scale_features(
            benign_test[constants.FEATURES].to_numpy()
        )

        X_malicious_test = self.feature_builder.scale_features(
            mal_test[constants.FEATURES].to_numpy()
        )

        trainloader, validation_loader = self.data_loader.create_loader(
            X_train,
            X_Validation,
            baseline=True
        )

        if len(malicious) >= 2:
            assert set(mal_train.index).isdisjoint(mal_test.index)

        return (
            trainloader,
            validation_loader,
            X_benign_test,
            X_malicious_test,
            X_Validation,
            X_train_classifier,
            y_class,
            phase_malicious_test
        )