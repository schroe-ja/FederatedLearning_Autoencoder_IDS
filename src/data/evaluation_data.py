from dataclasses import dataclass

import numpy as np

@dataclass
class EvaluationData:
    X_benign_test: np.ndarray
    X_malicious_test: np.ndarray
    X_iotpot_test: np.ndarray
    X_Validation: np.ndarray
    X_train_dt: np.ndarray
    y_dt: np.ndarray
    phase_malicious_test: np.ndarray