import time

from flwr.app import ArrayRecord, MetricRecord

from src.tinyfl.sota.evaluation_pipeline.model_test import ModelTest
from src.tinyfl.sota.evaluation_pipeline.global_evaluation import GlobalEvaluation

class EvaluationManager:
    def __init__(self, baseline: bool = False):
        self.baseline = baseline

    def run(self, server_round: int, arrays: ArrayRecord) -> MetricRecord:
        print("Starting evaluation pipeline...")

        global_eval = GlobalEvaluation()
        model_test = ModelTest()

        start_time = time.time()

        print("Load global model...")
        # ---- 1. Load global model ----
        device = torch.device("cpu")
        model = load_global_model(arrays, device)

        print("Load evaluation data...")
        # ---- 2. Load evaluation data ----
        data = global_eval.load_evaluation_data(self.baseline)
        test_results = model_test.test(net, data, device, 1000, self.baseline)

        print("Prepare and combine predictions...")
        # ---- 3. Prepare and combine predictions ----
        pp = prepare_predictions(test_results, data)
        cp = combine_predictions(data, pp)

        print("Create evaluation dictionaries...")
        # ---- 4. Create evaluation dictionaries ----
        datasets = create_evaluation_datasets(data, pp)

        print_evaluation_results(cp, datasets)

        end_time = time.time()

        print("Evaluation:")
        ids_eval = EvaluationMetrics(
            cp["y_true"],
            cp["y_pred"],
            cp["y_pred_percentile"],
            cp["y_proba"],
            cp["errors_full"],
            start_time,
            end_time,
            datasets=datasets
        )

        return MetricRecord(ids_eval.metrics())
