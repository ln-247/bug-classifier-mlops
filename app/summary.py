import pandas as pd

logs = pd.read_json("artifacts/requests.jsonl", lines=True)
logs = logs[logs["route"] == "/predict"]

summary = logs.groupby(["version", "status"], as_index=False).agg(
    requests=("request_id", "count"),
    mean_duration_ms=("duration_ms", "mean"),
    mean_inference_ms=("inference_ms", "mean"),
    mean_input_chars=("input_chars", "mean")).round(3)

print(summary.to_string(index=False))
summary.to_json("artifacts/summary.json", orient="records", indent=2)