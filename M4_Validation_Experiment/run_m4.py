"""Select PRNet training epochs on internal M4 validation, then refit the model."""
import argparse
import csv
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

EXPERIMENT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.m4 import M4Dataset, M4Meta
from models.PRNet import Model
from utils.losses import smape_loss
from utils.m4_summary import M4Summary
from utils.tools import adjust_learning_rate

CYCLES = dict(Yearly=1, Quarterly=4, Monthly=12, Weekly=52, Daily=7, Hourly=24)
FILES = M4Meta.seasonal_patterns
TUNING_CANDIDATES = ((2, 0.001), (4, 0.001), (2, 0.0005), (4, 0.0005))


def split_histories(histories, horizon):
    training = []
    validation = []
    for index, history in enumerate(histories):
        cut = len(history) - horizon
        if cut < 2 or len(history) - cut < horizon:
            training.append(history)
            continue

        training.append(history[:cut])
        validation.append((index, cut))
    return training, validation


def padded_history(history, length):
    window = np.zeros(length, dtype=np.float32)
    tail = history[-length:]
    window[length - len(tail):] = tail
    return window


class TrainingWindows(Dataset):
    def __init__(self, histories, group, horizon, lookback):
        self.histories = [history for history in histories if len(history) >= 2]
        self.horizon = horizon
        self.lookback = lookback
        self.cycle = CYCLES[group]
        self.sampling_limit = int(M4Meta.history_size[group] * horizon)

    def __len__(self):
        return len(self.histories)

    def __getitem__(self, index):
        history = self.histories[index]
        cut = np.random.randint(max(1, len(history) - self.sampling_limit), len(history))
        past = padded_history(history[:cut], self.lookback)
        future = history[cut:cut + self.horizon]
        target = np.zeros(self.horizon, dtype=np.float32)
        mask = np.zeros_like(target)
        target[:len(future)] = future
        mask[:len(future)] = 1
        return past, target, mask, cut % self.cycle


class ValidationWindows(Dataset):
    def __init__(self, histories, windows, lookback):
        self.histories = histories
        self.windows = windows
        self.lookback = lookback

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        series_index, cut = self.windows[index]
        history = self.histories[series_index]
        return padded_history(history[:cut], self.lookback), history[cut:]


def group_data(data, group):
    selected = data.groups == group
    histories = [
        np.asarray(values[~np.isnan(values)], dtype=np.float32)
        for values in data.values[selected]
    ]
    return data.ids[selected], histories


def predict(model, past):
    # Preserve the original M4 inference phase for validation and testing.
    phase = torch.zeros(past.size(0), dtype=torch.long, device=past.device)
    return model(past.unsqueeze(-1), phase).squeeze(-1)


@torch.no_grad()
def validation_loss(model, batches, device):
    model.eval()
    total_loss = 0.0
    for past, target in batches:
        target = target.to(device)
        prediction = predict(model, past.to(device))
        denominator = target.abs() + prediction.abs()
        denominator = denominator.masked_fill(denominator == 0, 1.0)
        loss = 200 * ((prediction - target).abs() / denominator).mean(dim=1)
        total_loss += loss.double().sum().item()
    return total_loss / len(batches.dataset)


def start_training(histories, group, model_config, args, device):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dataset = TrainingWindows(histories, group, model_config["pred_len"], model_config["seq_len"])
    batches = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                         num_workers=args.workers)
    model = Model(SimpleNamespace(**model_config)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    return model, optimizer, batches


def train_epoch(model, optimizer, batches, criterion, frequency, device):
    model.train()
    train_total = 0.0
    for past, target, mask, phase in batches:
        past, target, mask, phase = (tensor.to(device)
                                     for tensor in (past, target, mask, phase))
        optimizer.zero_grad()
        prediction = model(past.unsqueeze(-1), phase).squeeze(-1)
        loss = criterion(past, frequency, prediction, target, mask)
        loss.backward()
        optimizer.step()
        train_total += loss.detach().item() * len(past)

    train_score = train_total / len(batches.dataset)
    if not math.isfinite(train_score):
        raise ValueError("Non-finite training loss.")
    return train_score


def select_epoch(group, histories, model_config, args, device, group_dir):
    horizon = model_config["pred_len"]
    training, windows = split_histories(histories, horizon)
    if not windows:
        raise ValueError(f"{group}: no sequence has a full horizon in the validation split.")

    model, optimizer, train_batches = start_training(training, group, model_config, args, device)
    validation = ValidationWindows(histories, windows, model_config["seq_len"])
    val_batches = DataLoader(validation, batch_size=args.batch_size)
    validation_series = len(validation)
    training_series = len(train_batches.dataset)
    details = dict(model_config, learning_rate=args.learning_rate, training_series=training_series,
                   validation_series=validation_series, validation_windows=len(windows),
                   short_training_only_series=training_series - validation_series,
                   excluded_from_training=len(histories) - training_series)
    print(f"{group} selection split: {details}", flush=True)

    criterion = smape_loss()
    frequency = M4Meta.frequency_map[group]
    best_loss = math.inf
    best_epoch = 0
    with (group_dir / "selection_epochs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_smape", "validation_smape", "learning_rate",
                         "seconds", "validation_improved"])
        for epoch in range(1, args.train_epochs + 1):
            start = time.monotonic()
            train_score = train_epoch(model, optimizer, train_batches, criterion, frequency, device)
            score = validation_loss(model, val_batches, device)
            if not math.isfinite(score):
                raise ValueError(f"{group}: non-finite validation loss at epoch {epoch}.")
            improved = score < best_loss
            if improved:
                best_loss, best_epoch = score, epoch
            elapsed = time.monotonic() - start
            writer.writerow([epoch, train_score, score, optimizer.param_groups[0]["lr"],
                             elapsed, improved])
            stream.flush()
            print(f"{group} selection epoch {epoch}: train={train_score:.6f} val={score:.6f} "
                  f"seconds={elapsed:.1f}{' best validation' if improved else ''}", flush=True)
            if epoch - best_epoch >= args.patience:
                break
            adjust_learning_rate(optimizer, None, epoch, args, printout=False)

    details.update(best_epoch=best_epoch, best_validation_smape=best_loss,
                   selection_epochs_run=epoch)
    (group_dir / "selection.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    return details


def model_config_for_group(group, lookback_multiple):
    horizon = M4Meta.horizons_map[group]
    return dict(seq_len=lookback_multiple * horizon, pred_len=horizon, enc_in=1,
                cycle=CYCLES[group], d_model=512, dropout=0.0,
                use_revin=True, reduction=4, gate_activation="relu")


def load_baseline_selections(run_dir, groups, args):
    source_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    settings = ("device", "seed", "train_epochs", "patience", "batch_size", "workers", "lradj")
    if (any(source_config.get(key) != getattr(args, key) for key in settings)
            or source_config.get("validation_holdout") != "last_forecast_horizon"
            or source_config.get("learning_rate") != TUNING_CANDIDATES[0][1]
            or Path(source_config.get("data_root", "")).resolve() != args.data_root
            or source_config.get("tune", False)):
        raise ValueError("Validation reuse requires a matching non-tuning 2H baseline run.")

    selections = {}
    for group in groups:
        path = run_dir / group / "selection.json"
        details = json.loads(path.read_text(encoding="utf-8"))
        model_config = model_config_for_group(group, TUNING_CANDIDATES[0][0])
        if (any(details.get(key) != value for key, value in model_config.items())
                or not 1 <= details["best_epoch"] <= args.train_epochs
                or not math.isfinite(details["best_validation_smape"])):
            raise ValueError(f"Incompatible baseline validation result: {path}")
        selections[group] = dict(details, learning_rate=TUNING_CANDIDATES[0][1],
                                 validation_source=str(path))
    return selections


def tune_group(group, histories, args, device, group_dir, baseline):
    rows = []
    for lookback_multiple, learning_rate in TUNING_CANDIDATES:
        label = f"{lookback_multiple}H_lr{learning_rate:g}"
        model_config = model_config_for_group(group, lookback_multiple)
        if baseline is not None and (lookback_multiple, learning_rate) == TUNING_CANDIDATES[0]:
            selection = baseline
            print(f"{group} candidate {label}: using existing validation result", flush=True)
        else:
            candidate_dir = group_dir / "tuning" / label
            candidate_dir.mkdir(parents=True)
            candidate_args = argparse.Namespace(**dict(vars(args), learning_rate=learning_rate))
            print(f"{group} candidate {label}", flush=True)
            selection = select_epoch(group, histories, model_config, candidate_args, device,
                                     candidate_dir)
            selection["validation_source"] = str((candidate_dir / "selection.json").relative_to(group_dir))
        rows.append((model_config, selection))

    winner = min(range(len(rows)), key=lambda i: rows[i][1]["best_validation_smape"])
    with (group_dir / "tuning_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["lookback_multiple", "lookback", "learning_rate", "best_epoch",
                         "validation_smape", "selected", "validation_source"])
        for index, (config, result) in enumerate(rows):
            writer.writerow([config["seq_len"] // config["pred_len"], config["seq_len"],
                             result["learning_rate"], result["best_epoch"],
                             result["best_validation_smape"], index == winner,
                             result["validation_source"]])

    model_config, selection = rows[winner]
    (group_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"{group} selected lookback={model_config['seq_len']} "
          f"lr={selection['learning_rate']:g} val={selection['best_validation_smape']:.6f}",
          flush=True)
    return model_config, selection


def train_group(group, histories, args, device, run_dir, baseline):
    group_dir = run_dir / group
    group_dir.mkdir()
    if args.tune:
        model_config, selection = tune_group(group, histories, args, device, group_dir, baseline)
    else:
        model_config = model_config_for_group(group, 2)
        selection = select_epoch(group, histories, model_config, args, device, group_dir)
    best_epoch = selection["best_epoch"]
    args = argparse.Namespace(**dict(vars(args), learning_rate=selection["learning_rate"]))

    model, optimizer, batches = start_training(histories, group, model_config, args, device)
    print(f"{group} refit: {best_epoch} epochs on {len(batches.dataset)} full training histories",
          flush=True)
    criterion = smape_loss()
    frequency = M4Meta.frequency_map[group]
    with (group_dir / "refit_epochs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_smape", "learning_rate", "seconds"])
        for epoch in range(1, best_epoch + 1):
            start = time.monotonic()
            train_score = train_epoch(model, optimizer, batches, criterion, frequency, device)
            elapsed = time.monotonic() - start
            writer.writerow([epoch, train_score, optimizer.param_groups[0]["lr"], elapsed])
            stream.flush()
            print(f"{group} refit epoch {epoch}/{best_epoch}: train={train_score:.6f} "
                  f"seconds={elapsed:.1f}", flush=True)
            adjust_learning_rate(optimizer, None, epoch, args, printout=False)

    torch.save(model.state_dict(), group_dir / "checkpoint.pth")
    return model.eval()


@torch.no_grad()
def save_forecasts(model, group, series_ids, histories, args, device, run_dir):
    horizon = M4Meta.horizons_map[group]
    inputs = np.stack([padded_history(history, model.seq_len) for history in histories])
    batches = DataLoader(torch.from_numpy(inputs), batch_size=args.batch_size)
    forecasts = np.concatenate([predict(model, past.to(device)).cpu().numpy()
                                for past in batches])
    if not np.isfinite(forecasts).all():
        raise ValueError(f"{group}: non-finite forecast.")
    columns = [f"V{i + 1}" for i in range(horizon)]
    table = pd.DataFrame(forecasts, columns=columns)
    # Existing M4Summary expects numeric-only forecasts in official metadata order.
    table.to_csv(run_dir / f"{group}_forecast.csv", index=False)
    pd.Series(series_ids, name="id").to_csv(run_dir / group / "series_ids.csv", index=False)
    return forecasts


def summarize_m4(data_root, run_dir):
    missing = [f"{group}_forecast.csv" for group in FILES
               if not (run_dir / f"{group}_forecast.csv").is_file()]
    if missing:
        raise ValueError(f"Complete all six groups before summarizing. Missing: {', '.join(missing)}")

    smape, owa, mape, mase = M4Summary(str(run_dir) + "/", str(data_root)).evaluate()
    metrics = dict(sMAPE=smape, MAPE=mape, MASE=mase, OWA=owa)
    save_metrics(metrics, run_dir)
    lines = ["PRNet", *(f"{name.lower()}: {dict(values)}" for name, values in metrics.items())]
    summary = "\n".join(lines) + "\n"
    (run_dir / "m4_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="", flush=True)


def save_metrics(metrics, run_dir):
    payload = json.dumps(metrics, indent=2, allow_nan=False)
    (run_dir / "test_metrics.json").write_text(payload + "\n", encoding="utf-8")


def evaluate(groups, predictions, data_root, run_dir):
    if groups == FILES:
        summarize_m4(data_root, run_dir)
    else:
        test_data = M4Dataset.load(training=False, dataset_file=data_root)
        metrics = {"sMAPE": {}}
        for group in groups:
            _, targets = group_data(test_data, group)
            target = np.stack(targets)
            forecast = predictions[group]
            if forecast.shape != target.shape:
                raise ValueError(f"{group}: official target and prediction dimensions differ.")
            denominator = np.abs(forecast) + np.abs(target)
            denominator[denominator == 0] = 1.0
            metrics["sMAPE"][group] = float(np.mean(200 * np.abs(forecast - target) / denominator))
        save_metrics(metrics, run_dir)
        print(f"smape: {metrics['sMAPE']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["all", *FILES], default="all")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "dataset" / "m4")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--tune", action="store_true",
                        help="Select lookback and learning rate using internal validation.")
    parser.add_argument("--reuse-validation-run", type=Path,
                        help="Reuse the 2H baseline validation logs from a compatible run.")
    parser.add_argument("--summarize-run", type=Path,
                        help="Summarize six existing forecast CSVs without training.")
    args = parser.parse_args()
    if args.summarize_run is not None:
        try:
            summarize_m4(args.data_root.resolve(), args.summarize_run.resolve())
        except ValueError as error:
            parser.error(str(error))
        return

    if min(args.train_epochs, args.patience, args.batch_size) < 1 or args.workers < 0:
        parser.error("Epochs, patience and batch size must be positive. Workers cannot be negative.")
    if args.reuse_validation_run and not args.tune:
        parser.error("--reuse-validation-run requires --tune.")
    if args.tune and args.learning_rate != TUNING_CANDIDATES[0][1]:
        parser.error("--tune uses its fixed grid instead of a custom --learning-rate.")

    args.data_root = args.data_root.resolve()
    args.lradj = "type3"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a local check.")

    groups = FILES if args.group == "all" else [args.group]
    baselines = {}
    if args.reuse_validation_run:
        args.reuse_validation_run = args.reuse_validation_run.resolve()
        try:
            baselines = load_baseline_selections(args.reuse_validation_run, groups, args)
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(str(error))

    training_data = M4Dataset.load(training=True, dataset_file=args.data_root)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    mode = "_tune" if args.tune else ""
    run_dir = EXPERIMENT_ROOT / "runs" / f"{stamp}_{args.group}_seed{args.seed}{mode}"
    run_dir.mkdir(parents=True)
    config = dict(vars(args), validation_holdout="last_forecast_horizon",
                  refit_full_training_history=True)
    if args.tune:
        config["tuning_candidates"] = [
            dict(lookback_multiple=lookback_multiple, learning_rate=learning_rate)
            for lookback_multiple, learning_rate in TUNING_CANDIDATES
        ]
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Output: {run_dir}", flush=True)
    predictions = {}
    for group in groups:
        series_ids, histories = group_data(training_data, group)
        model = train_group(group, histories, args, device, run_dir, baselines.get(group))
        predictions[group] = save_forecasts(model, group, series_ids, histories,
                                            args, device, run_dir)
    # Only after every requested checkpoint and forecast is finalized.
    evaluate(groups, predictions, args.data_root, run_dir)


if __name__ == "__main__":
    main()
