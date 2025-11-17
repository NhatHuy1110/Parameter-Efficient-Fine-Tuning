import json

def save_metrics(metrics: dict, save_path: str):
    with open(save_path, "w") as f:
        json.dump(metrics, f, indent=4)


def load_metrics(path):
    with open(path, "r") as f:
        return json.load(f)
