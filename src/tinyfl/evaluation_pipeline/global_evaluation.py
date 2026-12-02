import numpy as np

from typing import Any

from flwr.app import ArrayRecord, MetricRecord

from src.tinyfl import constants
from src.tinyfl.autoencoder import Autoencoder
from src.tinyfl.sota.dataset_pipeline.data_manager import DataManager
from src.data.evaluation_data import EvaluationData

class GlobalEvaluation:
    def __init__(self):
        self.data_manager = DataManager()

    def load_evaluation_data(self, baseline: bool = False) -> EvaluationData:

        X_benign_test, X_malicious_test, X_Validation, X_train_dt, y_dt, phase_malicious_test = self.data_manager.load_global_data(baseline)

        return EvaluationData(
            X_benign_test=X_benign_test,
            X_malicious_test=X_malicious_test,
            X_iotpot_test=self.data_manager.load_iotpot_data(
                constants.IOTPOT_BINARY_INFO_FILE
            ),
            X_Validation=X_Validation,
            X_train_dt=X_train_dt,
            y_dt=y_dt,
            phase_malicious_test=phase_malicious_test
        )

    def load_global_model(self, arrays: ArrayRecord) -> Autoencoder:

        # Load the model and initialize it with the received weights
        model = Autoencoder(constants.INPUT_DIM)

        model.load_state_dict(arrays.to_torch_state_dict())

        return model.to(device)

    def prepare_predictions(self, test_results: dict[str, Any], data: EvaluationData) -> dict[str, np.ndarray]:

        y_pred_iotpot_percentile = test_results["y_pred_iotpot_percentile"]
        y_pred_iotpot = test_results["y_pred_iotpot"]

        y_true = np.concatenate([
            np.zeros(len(data.X_benign_test), dtype=int),
            np.ones(len(data.X_malicious_test), dtype=int),
        ])

        # Map test() outputs to the names used by the metric code
        y_pred_benign_ae = test_results["y_pred_benign_percentile"]
        y_pred_malicious_ae = test_results["y_pred_malicious_percentile"]

        y_pred_benign_dt = test_results["y_pred_benign"]
        y_pred_malicious_dt = test_results["y_pred_malicious"]

        y_proba_benign_dt = test_results["y_proba_benign"]
        y_proba_malicious_dt = test_results["y_proba_malicious"]

        phase_results_ae = phase_recall(
            y_pred_malicious_ae,
            data.phase_malicious_test,
            "AE"
        )

        phase_results_dt = phase_recall(
            y_pred_malicious_dt,
            data.phase_malicious_test,
            "AE + Decision Tree"
        )

        # Flatten arrays so metrics receive one-dimensional inputs
        errors_benign = np.asarray(test_results["errors_benign"]).ravel()
        errors_malicious = np.asarray(test_results["errors_malicious"]).ravel()

        y_pred_benign_ae = np.asarray(y_pred_benign_ae).ravel().astype(int)
        y_pred_malicious_ae = np.asarray(y_pred_malicious_ae).ravel().astype(int)
        y_pred_benign_dt = np.asarray(y_pred_benign_dt).ravel().astype(int)
        y_pred_malicious_dt = np.asarray(y_pred_malicious_dt).ravel().astype(int)

        y_proba_benign_dt = np.asarray(y_proba_benign_dt).ravel()
        y_proba_malicious_dt = np.asarray(y_proba_malicious_dt).ravel()

        y_pred_iotpot_ae = np.asarray(
            y_pred_iotpot_percentile
        ).ravel().astype(int)

        y_pred_iotpot_dt = np.asarray(
            y_pred_iotpot
        ).ravel().astype(int)

        return {
            "y_pred_benign_ae": y_pred_benign_ae,
            "y_pred_malicious_ae": y_pred_malicious_ae,
            "y_pred_iotpot_ae": y_pred_iotpot_ae,
            "y_pred_benign_dt": y_pred_benign_dt,
            "y_pred_malicious_dt": y_pred_malicious_dt,
            "y_pred_iotpot_dt": y_pred_iotpot_dt,
            "y_proba_benign_dt": y_proba_benign_dt,
            "y_proba_malicious_dt": y_proba_malicious_dt,
            "errors_benign": errors_benign,
            "errors_malicious": errors_malicious
        }

    def combine_predictions(self, data: EvaluationData, predictions: dict[str, np.ndarray]) -> dict[str, np.ndarray]:

        return {
            "y_true": np.concatenate([
                np.zeros(len(data.X_benign_test), dtype=int),
                np.ones(len(data.X_malicious_test), dtype=int)
            ]),

            "y_pred_percentile": np.concatenate([
                predictions["y_pred_benign_ae"],
                predictions["y_pred_malicious_ae"]
            ]),

            "y_pred": np.concatenate([
                predictions["y_pred_benign_dt"],
                predictions["y_pred_malicious_dt"]
            ]),

            "y_proba": np.concatenate([
                predictions["y_proba_benign_dt"],
                predictions["y_proba_malicious_dt"]
            ]),

            "errors_full": np.concatenate([
                predictions["errors_benign"],
                predictions["errors_malicious"]
            ])
        }

    def create_evaluation_datasets(self, data: EvaluationData, predictions: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:

        phases = np.asarray(data.phase_malicious_test).ravel()

        scan_mask = phases == "scan"
        distribution_mask = phases == "distribution"

        return {
            "Benign": {
                "y_true": np.zeros(len(data.X_benign_test), dtype=int),
                "ae_pred": predictions["y_pred_benign_ae"],
                "dt_pred": predictions["y_pred_benign_dt"]
            },
            "Scan": {
                "y_true": np.ones(scan_mask.sum(), dtype=int),
                "ae_pred": predictions["y_pred_malicious_ae"][scan_mask],
                "dt_pred": predictions["y_pred_malicious_dt"][scan_mask]
            },
            "Distribution": {
                "y_true": np.ones(distribution_mask.sum(), dtype=int),
                "ae_pred": predictions["y_pred_malicious_ae"][distribution_mask],
                "dt_pred": predictions["y_pred_malicious_dt"][distribution_mask]
            },
            "IoTPOT": {
                "y_true": np.ones(len(data.X_iotpot_test), dtype=int),
                "ae_pred": predictions["y_pred_iotpot_ae"],
                "dt_pred": predictions["y_pred_iotpot_dt"]
            }
        }

    def validate_evaluation_data(self, data: EvaluationData) -> None:

        if np.asarray(data.phase_malicious_test).size != len(data.X_malicious_test):
            raise ValueError(
                "Attack phases do not match malicious test samples."
            )

        if len(data.X_benign_test) == 0 or len(data.X_malicious_test) == 0:
            raise ValueError(
                "The evaluation set must contain both benign and malicious samples."
            )

    def print_evaluation_results(self, combined: dict[str, np.ndarray],datasets: dict[str, dict[str, np.ndarray]]) -> None:

        benign_mask = combined["y_true"] == 0
        malicious_mask = combined["y_true"] == 1

        for model, key, dataset_key in [
            ("AE", "y_pred_percentile", "ae_pred"),
            ("AE-DT", "y_pred", "dt_pred")
        ]:

            benign = combined[key][benign_mask]
            malicious = combined[key][malicious_mask]
            iotpot = datasets["IoTPOT"][dataset_key]

            print(
                f"Benign test: {np.sum(benign == 1)} / "
                f"{len(benign)} flagged "
                f"({np.mean(benign == 1):.2%} false-positive rate, {model})"
            )

            print(
                f"Malicious test: {np.sum(malicious == 1)} / "
                f"{len(malicious)} detected "
                f"({np.mean(malicious == 1):.2%} recall, {model})"
            )

            print(
                f"IoTPOT malicious test: {np.sum(iotpot == 1)} / "
                f"{len(iotpot)} detected "
                f"({np.mean(iotpot == 1):.2%} recall, {model})"
            )