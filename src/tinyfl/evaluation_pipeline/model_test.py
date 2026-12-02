"""if-and-auto: A Flower / PyTorch app."""

import emlearn
import numpy as np
import torch

from typing import Any
from sklearn.tree import DecisionTreeClassifier

from src.tinyfl.evaluation_metrics import EvaluationMetrics
from src.tinyfl.autoencoder import Autoencoder, malicious_probability
from src.utils.dict_utils import merge_dicts
from src.data.evaluation_data import EvaluationData

class ModelTest:
    # DecisionTree (DT), alternative to unsupervised Thresholding, small for Tinyml deployment
    def decision_tree(features: dict[str, np.ndarray]) -> dict[str, Any]:

        md = 4
        cw = 'balanced'

        dt = DecisionTreeClassifier(max_depth=md, class_weight=cw) 
        dt_tinyml = DecisionTreeClassifier(max_depth=md, class_weight=cw) # This is for exporting to MCU

        dt.fit(X_features, features["y_dt"])  

        y_pred_benign = dt.predict(features["X_features_benign"])  
        y_proba_benign = malicious_probability(dt, features["X_features_benign"])  

        y_pred_malicious = dt.predict(features["X_features_malicious"])  
        y_proba_malicious = malicious_probability(dt, features["X_features_malicious"])

        y_pred_iotpot = dt.predict(features["X_features_iotpot"])
        y_proba_iotpot = malicious_probability(dt, features["X_features_iotpot"])  

        X_train_int16 = np.clip(features["X_features"], -32768, 32767).astype(np.int16) 
        dt_tinyml.fit(X_train_int16, features["y_dt"])

        c_model = emlearn.convert(dt_tinyml, method='inline')
        c_model.save(file='tree_model.h', name='my_model') 

        return {
            "y_pred_benign": y_pred_benign,
            "y_proba_benign": y_proba_benign,
            "y_pred_malicious": y_pred_malicious,
            "y_proba_malicious": y_proba_malicious,
            "y_pred_iotpot": y_pred_iotpot,
            "y_proba_iotpot": y_proba_iotpot
        }

    # Unsupervised Thresholding, Percentile
    def calculate_percentile(errors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:

        threshold_percentile = np.percentile(errors["errors_val"], 95)
        print("Threshold percentile: 95")

        y_pred_benign_percentile = (errors["errors_benign"] > threshold_percentile).astype(int)
        y_pred_malicious_percentile = (errors["errors_malicious"] > threshold_percentile).astype(int)
        y_pred_iotpot_percentile = (errors["errors_iotpot"] > threshold_percentile).astype(int)

        return {
            "y_pred_benign_percentile": y_pred_benign_percentile,
            "y_pred_malicious_percentile": y_pred_malicious_percentile,
            "y_pred_iotpot_percentile": y_pred_iotpot_percentile
        }

    def ae_test(net: Autoencoder, data: EvaluationData, device: torch.device, baseline: bool = False) -> dict[str, Any]:

        X_train_dt = torch.FloatTensor(data.X_train_dt).to(device) 
        X_benign_test = torch.FloatTensor(data.X_benign_test).to(device)
        X_malicious_test = torch.FloatTensor(data.X_malicious_test).to(device)
        X_iotpot_test = torch.as_tensor(data.X_iotpot_test, dtype=torch.float32, device=device)

        #encoding layer for classifier 
        X_train_encoded = net.encoder(X_train_dt).detach().cpu().numpy() 
        X_benign_encoded = net.encoder(X_benign_test).cpu().numpy()
        X_malicious_encoded = net.encoder(X_malicious_test).cpu().numpy()

        # Validation reconstruction errors
        X_val_tensor = torch.FloatTensor(data.X_Validation).to(device)
        recon_val = net(X_val_tensor)
        errors_val = torch.mean(torch.square(X_val_tensor - recon_val), dim=1).cpu().numpy()

        # reconstruction error for classifier
        recon_dt = net(X_train_dt)
        errors_dt = torch.mean(torch.square(X_train_dt - recon_dt), dim=1).cpu().numpy() 
        dt_stats = np.std(X_train_dt.cpu().numpy(), axis=1) 

        # reconstruction error of full Test set
        recon_benign = net(X_benign_test)
        errors_benign = torch.mean(
            torch.square(X_benign_test - recon_benign), dim=1
        ).cpu().numpy()
        stats_benign = np.std(X_benign_test.cpu().numpy(), axis=1)

        recon_malicious = net(X_malicious_test)
        errors_malicious = torch.mean(
            torch.square(X_malicious_test - recon_malicious), dim=1
        ).cpu().numpy()
        stats_malicious = np.std(X_malicious_test.cpu().numpy(), axis=1)

        recon_iotpot = net(X_iotpot_test)
        errors_iotpot = torch.mean(
            torch.square(X_iotpot_test - recon_iotpot), dim=1
        ).cpu().numpy()
        stats_iotpot = X_iotpot_test.std(
            dim=1,
            correction=1 if baseline else 0
        ).cpu().numpy()
        X_iotpot_encoded = net.encoder(X_iotpot_test).detach().cpu().numpy()

        return {
            "X_benign_encoded": X_benign_encoded,
            "X_train_encoded": X_train_encoded,
            "X_malicious_encoded": X_malicious_encoded,
            "X_iotpot_encoded": X_iotpot_encoded,
            "errors_benign": errors_benign,
            "errors_malicious": errors_malicious,
            "errors_dt": errors_dt,
            "errors_iotpot": errors_iotpot,
            "errors_val": errors_val,
            "dt_stats": dt_stats,
            "stats_benign": stats_benign,
            "stats_malicious": stats_malicious,
            "stats_iotpot": stats_iotpot
        }

    def test(net: Autoencoder, data: EvaluationData, device: torch.device, partition_id: int, baseline: bool = False) -> dict[str, Any]:

        quantization = 10000
        features = {}

        EvaluationMetrics.print_memory_usage()
        net.eval()

        if partition_id == 1000:
            print("Global Evaluation")
        else:
            print("Client: ", partition_id)

        net.to(device)

        with torch.no_grad():
            ae_test_results = self.ae_test(net, data, device, baseline)

        errors = {
            "errors_benign": ae_test_results["errors_benign"],
            "errors_malicious": ae_test_results["errors_malicious"],
            "errors_val": ae_test_results["errors_val"],
            "errors_iotpot": ae_test_results["errors_iotpot"],
        }

        X_features = np.column_stack([ 
            ae_test_results["X_train_encoded"] * quantization,  # AE latent * 10000 because int16 would make 0.006 to 0
            ae_test_results["errors_dt"] * quantization,  # Recon error * 10000 because int16 would make 0.006 to 0
            ae_test_results["dt_stats"] * quantization  # Flow stats * 10000 because int16 would make 0.006 to 0
        ])
        features["X_features"] = X_features

        X_features_benign = np.column_stack([
            ae_test_results["X_benign_encoded"] * quantization,
            ae_test_results["errors_benign"] * quantization,
            ae_test_results["stats_benign"] * quantization
        ])  
        features["X_features_benign"] = X_features_benign

        X_features_malicious = np.column_stack([
            ae_test_results["X_malicious_encoded"] * quantization,
            ae_test_results["errors_malicious"] * quantization,
            ae_test_results["stats_malicious"] * quantization
        ]) 
        features["X_features_malicious"] = X_features_malicious 

        X_features_iotpot = np.column_stack([
            ae_test_results["X_iotpot_encoded"] * quantization,
            ae_test_results["errors_iotpot"] * quantization,
            ae_test_results["stats_iotpot"] * quantization,
        ])
        features["X_features_iotpot"] = X_features_iotpot

        features["y_dt"] = data.y_dt

        test_results = merge_dicts(
            self.decision_tree(features),
            self.calculate_percentile(errors),
            {
                "errors_benign": ae_test_results["errors_benign"],
                "errors_malicious": ae_test_results["errors_malicious"]
            }
        )

        EvaluationMetrics.print_memory_usage()

        return test_results

