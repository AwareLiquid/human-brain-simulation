import os
import sys
import json
import time
import gzip
import traceback
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = r"E:\GitHub\AwareLiquid\human-brain-simulation"
WORK = r"E:\GitHub\_training"
STATE_FILE = os.path.join(WORK, "state.json")
RESULTS_FILE = os.path.join(WORK, "results.jsonl")
LOG_DIR = os.path.join(WORK, "logs")
AUTO_DIR = os.path.join(ROOT, "checkpoints", "auto")
HOURS = 24.0

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(AUTO_DIR, exist_ok=True)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
torch.set_num_threads(max(1, min(24, os.cpu_count() or 8)))

from sparse_snn import (  # noqa: E402
    SparseSNN,
    longtail_mask_ei,
    load_mnist,
    device,
)


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    try:
        with open(os.path.join(LOG_DIR, "driver.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    state = {
        "started_at": time.time(),
        "started_readable": now(),
        "hours": HOURS,
    }
    save_state(state)
    return state


def save_state(state):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)


def append_result(rec):
    with open(RESULTS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_fashion():
    def imgs(p):
        with gzip.open(p, "rb") as f:
            f.read(4)
            n = int.from_bytes(f.read(4), "big")
            r = int.from_bytes(f.read(4), "big")
            c = int.from_bytes(f.read(4), "big")
            return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, r * c)

    def labels(p):
        with gzip.open(p, "rb") as f:
            f.read(4)
            int.from_bytes(f.read(4), "big")
            return np.frombuffer(f.read(), dtype=np.uint8)

    d = os.path.join(ROOT, "data", "fashion")
    Xtr = imgs(os.path.join(d, "train-images-idx3-ubyte.gz")).astype(np.float32) / 255.0
    ytr = labels(os.path.join(d, "train-labels-idx1-ubyte.gz")).astype(np.int64)
    Xte = imgs(os.path.join(d, "t10k-images-idx3-ubyte.gz")).astype(np.float32) / 255.0
    yte = labels(os.path.join(d, "t10k-labels-idx1-ubyte.gz")).astype(np.int64)
    return Xtr, ytr, Xte, yte


_DATA = {}


def get_data(dataset):
    if dataset not in _DATA:
        if dataset == "mnist":
            _DATA[dataset] = load_mnist()
        elif dataset == "fashion":
            _DATA[dataset] = load_fashion()
        else:
            raise ValueError(dataset)
    return _DATA[dataset]


def train_snn(job, deadline):
    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])
    Xtr, ytr, Xte, yte = get_data(job["dataset"])
    in_dim, out_dim = Xtr.shape[1], 10
    hid = job["hid"]
    mask, sign = longtail_mask_ei(hid, in_dim, job["density"], seed=job["seed"])
    snn = SparseSNN(in_dim, hid, out_dim, mask, sign).to(device)
    opt = torch.optim.Adam(snn.parameters(), lr=job["lr"])
    Xt = torch.tensor(Xtr, device=device)
    yt = torch.tensor(ytr, device=device)
    n = len(Xt)
    batch = job["batch"]
    epochs_done = 0
    t0 = time.time()
    for ep in range(job["epochs"]):
        if time.time() > deadline:
            log(f"  deadline hit before epoch {ep + 1}/{job['epochs']}")
            break
        snn.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            out, _ = snn(Xt[idx])
            loss = F.cross_entropy(out, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        epochs_done = ep + 1
        log(f"  epoch {ep + 1}/{job['epochs']}: loss={total / n:.4f} elapsed={time.time() - t0:.0f}s")

    snn.eval()
    with torch.no_grad():
        Xte_t = torch.tensor(Xte, device=device)
        yte_t = torch.tensor(yte, device=device)
        accs = []
        frs = []
        for i in range(0, len(Xte_t), 512):
            out, fr = snn(Xte_t[i:i + 512])
            accs.append((out.argmax(1) == yte_t[i:i + 512]).float().sum().item())
            frs.append(float(fr) * len(out))
        acc = sum(accs) / len(Xte_t)
        fr = sum(frs) / len(Xte_t)
    dt = time.time() - t0
    ckpt = {
        "state_dict": {k: v.cpu() for k, v in snn.state_dict().items()},
        "sign": sign.cpu(),
        "config": {
            "in_dim": in_dim,
            "hid_dim": hid,
            "out_dim": out_dim,
            "T": 15,
            "decay": 0.9,
            "threshold": 1.0,
            "density": job["density"],
            "e_ratio": 0.6,
            "mask_seed": job["seed"],
            "dataset": job["dataset"],
            "epochs": epochs_done,
            "batch": batch,
            "lr": job["lr"],
        },
        "metrics": {
            "test_acc": acc,
            "firing_rate": fr,
            "train_seconds": round(dt, 1),
            "train_samples": int(n),
            "device": str(device),
            "seed": job["seed"],
            "job_id": job["id"],
        },
    }
    out_path = os.path.join(AUTO_DIR, job["id"] + ".pt")
    torch.save(ckpt, out_path)
    canonical = job.get("canonical")
    if canonical:
        torch.save(ckpt, os.path.join(ROOT, "checkpoints", canonical))
    log(f"  DONE {job['id']}: acc={acc:.4f} fr={fr:.4f} epochs={epochs_done} time={dt:.0f}s -> {out_path}")
    return {
        "job_id": job["id"],
        "kind": "sparse_snn",
        "dataset": job["dataset"],
        "seed": job["seed"],
        "hid": hid,
        "density": job["density"],
        "epochs_done": epochs_done,
        "epochs_target": job["epochs"],
        "test_acc": acc,
        "firing_rate": fr,
        "train_seconds": round(dt, 1),
        "checkpoint": out_path,
        "device": str(device),
        "finished_at": now(),
    }


def train_smnist(job, deadline):
    from sequential_mnist import build_recurrent, load_mnist_seq, evaluate as smnist_eval

    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])
    Xtr, ytr, Xte, yte = load_mnist_seq()
    n_train = job.get("n_train", 20000)
    snn = build_recurrent(hid=job.get("hid", 500), k=job.get("k", 20))
    opt = torch.optim.Adam(snn.parameters(), lr=job["lr"])
    Xt = torch.tensor(Xtr[:n_train], device=device)
    yt = torch.tensor(ytr[:n_train], device=device)
    n = len(Xt)
    batch = job["batch"]
    epochs_done = 0
    t0 = time.time()
    for ep in range(job["epochs"]):
        if time.time() > deadline:
            log(f"  deadline hit before epoch {ep + 1}/{job['epochs']}")
            break
        snn.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            out, _ = snn(Xt[idx])
            loss = F.cross_entropy(out, yt[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(snn.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        epochs_done = ep + 1
        log(f"  epoch {ep + 1}/{job['epochs']}: loss={total / n:.4f} elapsed={time.time() - t0:.0f}s")
    acc = smnist_eval(snn, Xte[:2000], yte[:2000])
    dt = time.time() - t0
    out_path = os.path.join(AUTO_DIR, job["id"] + ".pt")
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in snn.state_dict().items()},
            "config": {
                "hid": job.get("hid", 500),
                "k": job.get("k", 20),
                "epochs": epochs_done,
                "lr": job["lr"],
                "seed": job["seed"],
                "n_train": n_train,
            },
            "metrics": {"test_acc": acc, "train_seconds": round(dt, 1), "device": str(device)},
        },
        out_path,
    )
    log(f"  DONE {job['id']}: acc={acc:.4f} epochs={epochs_done} time={dt:.0f}s -> {out_path}")
    return {
        "job_id": job["id"],
        "kind": "recurrent_smnist",
        "seed": job["seed"],
        "epochs_done": epochs_done,
        "epochs_target": job["epochs"],
        "test_acc": acc,
        "train_seconds": round(dt, 1),
        "checkpoint": out_path,
        "device": str(device),
        "finished_at": now(),
    }


def base_jobs():
    jobs = []
    for dataset in ("mnist", "fashion"):
        for seed in (0, 1, 2, 3, 4, 5):
            jobs.append(
                {
                    "id": f"{dataset}_seed{seed}_full",
                    "kind": "sparse_snn",
                    "dataset": dataset,
                    "seed": seed,
                    "hid": 800,
                    "density": 0.05,
                    "epochs": 12,
                    "batch": 128,
                    "lr": 1e-3,
                    "canonical": f"sparse_snn_{dataset}.pt" if seed == 0 else None,
                }
            )
    extra = [
        (10, 1000, 0.03, 12),
        (11, 1000, 0.10, 12),
        (12, 1200, 0.02, 12),
        (13, 1200, 0.05, 12),
        (14, 600, 0.05, 12),
    ]
    for dataset in ("mnist", "fashion"):
        for seed, hid, dens, epochs in extra:
            jobs.append(
                {
                    "id": f"{dataset}_hid{hid}_d{int(dens * 100)}_seed{seed}",
                    "kind": "sparse_snn",
                    "dataset": dataset,
                    "seed": seed,
                    "hid": hid,
                    "density": dens,
                    "epochs": epochs,
                    "batch": 128,
                    "lr": 1e-3,
                    "canonical": None,
                }
            )
    for seed in (0, 1):
        jobs.append(
            {
                "id": f"smnist_recurrent_seed{seed}",
                "kind": "recurrent_smnist",
                "seed": seed,
                "hid": 500,
                "k": 20,
                "epochs": 15,
                "batch": 128,
                "lr": 5e-4,
                "n_train": 20000,
            }
        )
    return jobs


def main():
    state = load_state()
    deadline = state["started_at"] + state["hours"] * 3600
    log(f"driver start: started_at={state['started_readable']} deadline={datetime.datetime.fromtimestamp(deadline).strftime('%Y-%m-%d %H:%M:%S')} device={device} threads={torch.get_num_threads()}")

    base = base_jobs()
    round_idx = 0
    while time.time() < deadline:
        jobs = base if round_idx == 0 else [
            {
                **j,
                "seed": j["seed"] + 1000 * round_idx,
                "id": j["id"] + f"_r{round_idx}",
                "canonical": None,
            }
            for j in base
        ]
        round_idx += 1
        for job in jobs:
            if time.time() >= deadline:
                break
            out = os.path.join(AUTO_DIR, job["id"] + ".pt")
            if os.path.exists(out):
                log(f"skip existing {job['id']}")
                continue
            log(f"START {job['id']} kind={job['kind']} dataset={job.get('dataset')} seed={job['seed']}")
            try:
                if job["kind"] == "sparse_snn":
                    rec = train_snn(job, deadline)
                elif job["kind"] == "recurrent_smnist":
                    rec = train_smnist(job, deadline)
                else:
                    continue
                append_result(rec)
            except Exception as e:
                tb = traceback.format_exc()
                log(f"ERROR {job['id']}: {e}\n{tb}")
                append_result({"job_id": job["id"], "error": str(e), "finished_at": now()})
    log("deadline reached; driver exits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
