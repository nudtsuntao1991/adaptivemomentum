import os
import argparse
import numpy as np
import gzip

import torch
import torch.nn as nn
from tensorboardX import SummaryWriter

import optimizer
import lion_pytorch


def set_lr(optim, lr):
    for group in optim.param_groups:
        group["lr"] = lr


def accuracy_topk(output, target, topk=(1, 5)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0).item()
            res.append(correct_k / batch_size)
        return res


def make_loader(dataset, batch_size, shuffle, num_workers):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )


def evaluate(model, testloader, criterion, device, topk=(1, 5)):
    model.eval()
    total = 0
    correct1_sum = 0.0
    correct5_sum = 0.0
    total_loss = 0.0
    total_step = 0

    with torch.no_grad():
        for tx, ty in testloader:
            total_step += 1
            tx = tx.to(device, non_blocking=True)
            ty = ty.to(device, non_blocking=True)

            logits = model(tx)
            tloss = criterion(logits, ty)

            accs = accuracy_topk(logits, ty, topk=topk)
            acc1 = accs[0]
            acc5 = accs[1] if len(accs) > 1 else 0.0
            bs = ty.size(0)

            correct1_sum += acc1 * bs
            correct5_sum += acc5 * bs
            total += bs
            total_loss += tloss.item()

    test_acc1 = correct1_sum / max(1, total)
    test_acc5 = correct5_sum / max(1, total)
    avg_test_loss = total_loss / max(1, total_step)
    return avg_test_loss, test_acc1, test_acc5


# -----------------------------
# Data: UCI covtype.data.gz loader
# -----------------------------
def _split_train_test(X, y, test_ratio, seed):
    n = X.shape[0]
    rng = np.random.RandomState(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_test = int(round(n * test_ratio))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


def _standardize_continuous(X_train, X_test, cont_idx):
    if len(cont_idx) == 0:
        return X_train, X_test
    mean = X_train[:, cont_idx].mean(axis=0, keepdims=True)
    std = X_train[:, cont_idx].std(axis=0, keepdims=True)
    std = np.where(std < 1e-12, 1.0, std)
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[:, cont_idx] = (X_train[:, cont_idx] - mean) / std
    X_test[:, cont_idx] = (X_test[:, cont_idx] - mean) / std
    return X_train, X_test


def load_covtype_from_gz(root, test_ratio=0.2, seed=125025):
    """
    Expect: root/covtype.data.gz
    Format: each row has 55 comma-separated values: 54 features + 1 label (1..7).
    """
    path = os.path.join(root, "covtype.data.gz")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Cannot find {path}. Directory files: {os.listdir(root)}"
        )

    # Fast path if pandas exists
    try:
        import pandas as pd
        df = pd.read_csv(path, header=None, compression="gzip")
        data = df.to_numpy()
    except Exception:
        # Pure numpy fallback (slower but dependency-free)
        with gzip.open(path, "rt") as f:
            data = np.loadtxt(f, delimiter=",")

    # data: [N,55]
    if data.ndim != 2 or data.shape[1] < 2:
        raise RuntimeError(f"Unexpected data shape from {path}: {data.shape}")

    X = data[:, :-1].astype(np.float32)
    y = data[:, -1].astype(np.int64)

    # UCI labels are 1..7 -> convert to 0..6
    if y.min() == 1 and y.max() == 7:
        y = y - 1

    return _split_train_test(X, y, test_ratio=test_ratio, seed=seed)


class CovertypeDataset(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))

    def __len__(self):
        return self.X.size(0)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# -----------------------------
# Model: simple Tabular Transformer (numeric tokenizer + CLS)
# -----------------------------
class NumericFeatureTokenizer(nn.Module):
    """
    token_i = x_i * W_i + b_i, W_i,b_i in R^{d_model}
    Input:  x [B,F]
    Output: t [B,F,d]
    """
    def __init__(self, n_features, d_model):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_model))
        self.bias = nn.Parameter(torch.empty(n_features, d_model))
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        x = x.unsqueeze(-1)  # [B,F,1]
        return x * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)  # [B,F,d]


class TabularTransformer(nn.Module):
    def __init__(self, n_features, n_classes, d_model=192, nhead=8, num_layers=3,
                 dim_feedforward=None, dropout=0.1):
        super().__init__()
        if dim_feedforward is None:
            dim_feedforward = 4 * d_model

        self.tokenizer = NumericFeatureTokenizer(n_features, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.feature_embed = nn.Parameter(torch.zeros(1, 1 + n_features, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.feature_embed, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        t = self.tokenizer(x)  # [B,F,d]
        B = t.size(0)
        cls = self.cls_token.expand(B, -1, -1)  # [B,1,d]
        tokens = torch.cat([cls, t], dim=1)     # [B,1+F,d]
        tokens = tokens + self.feature_embed
        tokens = self.encoder(tokens)
        out = self.norm(tokens[:, 0])
        return self.head(out)


def train(args):
    device = torch.device(f"cuda:{args.gpu[0]}") if torch.cuda.is_available() else torch.device("cpu")
    print("device:", device)

    np.random.seed(args.rand_seed)
    torch.manual_seed(args.rand_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.rand_seed)

    # ---- load data ----
    X_train, y_train, X_test, y_test = load_covtype_from_gz(
        root=args.data_root, test_ratio=args.test_ratio, seed=args.rand_seed
    )
    n_features = X_train.shape[1]
    n_classes = int(max(y_train.max(), y_test.max()) + 1)

    # Covertype: first 10 are continuous, remaining are binary indicators (44)
    if not args.no_standardize:
        cont_idx = list(range(min(10, n_features)))
        X_train, X_test = _standardize_continuous(X_train, X_test, cont_idx)

    trainset = CovertypeDataset(X_train, y_train)
    testset = CovertypeDataset(X_test, y_test)

    trainloader = make_loader(trainset, args.batch_size, True, args.num_workers)
    testloader = make_loader(testset, args.eval_batch_size, False, args.num_workers)

    topk = (1, 5) if n_classes >= 5 else (1,)
    criterion = nn.CrossEntropyLoss()

    # ---- model ----
    model = TabularTransformer(
        n_features=n_features,
        n_classes=n_classes,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.depth,
        dropout=args.dropout,
    ).to(device)

    os.makedirs(args.log_dir, exist_ok=True)
    task_name = (
        f"data-Covertype_model-TabTransformer_F{n_features}_C{n_classes}_"
        f"lr{args.lr}_alg{args.Algorithm}/"
    )
    writer = SummaryWriter(log_dir=os.path.join(args.log_dir, task_name))

    # ---- optimizer ----
    if args.Algorithm == "ADAM":
        optim = torch.optim.Adam(
            model.parameters(), lr=args.lr, betas=(args.theta, args.zeta),
            weight_decay=args.weight_decay
        )
    elif args.Algorithm == "ADAMW":
        optim = torch.optim.AdamW(
            model.parameters(), lr=args.lr, betas=(args.theta, args.zeta),
            weight_decay=args.weight_decay
        )
    elif args.Algorithm == "Ada2m":
        optim = optimizer.Ada2m(model.parameters(), lr=args.lr, 
            weight_decay=args.weight_decay)
    elif args.Algorithm == "LION":
        optim = lion_pytorch.Lion(
            model.parameters(), lr=args.lr, betas=(args.theta, args.zeta),
            weight_decay=args.weight_decay
        )
    elif args.Algorithm == "QHMAdam":
        optim = optimizer.QHMAdam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.Algorithm == "ASHB":
        optim = optimizer.ASHB(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.Algorithm == "SGDM":
        optim = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.theta,
                                weight_decay=args.weight_decay)
    else:
        print("NOT Implement!")
        writer.close()
        return 0

    current_lr = args.lr
    set_lr(optim, current_lr)

    step = 0
    for epoch in range(args.epoch):
        epoch_idx = epoch + 1

        # a sensible default schedule for Adam-like
        if (not args.no_lr_decay) and epoch_idx in args.lr_decay_epochs:
            current_lr *= args.lr_decay_gamma
            set_lr(optim, current_lr)
            print(f"[LR DECAY] epoch={epoch_idx}, lr -> {current_lr}")

        model.train()
        train_loss_sum = 0.0
        train_batches = 0
        correct1_sum = 0.0
        total_sum = 0

        for x, y in trainloader:
            step += 1
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optim.zero_grad(set_to_none=True)

            if hasattr(optim, "prev_step"):
                optim.prev_step()

            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optim.step()

            train_loss_sum += loss.item()
            train_batches += 1

            with torch.no_grad():
                pred = logits.argmax(dim=1)
                correct1_sum += (pred == y).float().sum().item()
                total_sum += y.size(0)

            if args.max_iter > 0 and step >= args.max_iter:
                break

        avg_train_loss = train_loss_sum / max(1, train_batches)
        train_acc1 = correct1_sum / max(1, total_sum)

        avg_test_loss, test_acc1, test_acc5 = evaluate(model, testloader, criterion, device, topk=topk)

        writer.add_scalar("train_loss", avg_train_loss, epoch_idx)
        writer.add_scalar("train_acc_top1", train_acc1, epoch_idx)
        writer.add_scalar("test_loss", avg_test_loss, epoch_idx)
        writer.add_scalar("test_acc_top1", test_acc1, epoch_idx)
        if len(topk) > 1:
            writer.add_scalar("test_acc_top5", test_acc5, epoch_idx)
        writer.add_scalar("lr", optim.param_groups[0]["lr"], epoch_idx)

        if len(topk) > 1:
            print("epoch:", epoch_idx, "train_loss:", avg_train_loss, "train_top1:", train_acc1,
                  "test_loss:", avg_test_loss, "top1:", test_acc1, "top5:", test_acc5,
                  "lr:", optim.param_groups[0]["lr"])
        else:
            print("epoch:", epoch_idx, "train_loss:", avg_train_loss, "train_top1:", train_acc1,
                  "test_loss:", avg_test_loss, "top1:", test_acc1,
                  "lr:", optim.param_groups[0]["lr"])

        if args.max_iter > 0 and step >= args.max_iter:
            break

    torch.save(model.state_dict(), args.filename)
    writer.close()
    return 0


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=str, default="0")
    p.add_argument("--filename", type=str, default="model.pth")
    p.add_argument("--log_dir", type=str, default="logs/")

    # data
    p.add_argument("--data_root", type=str, default="CIFAR/dataset-tabular/covertype")
    p.add_argument("--test_ratio", type=float, default=0.2)
    p.add_argument("--no_standardize", action="store_true")
    p.add_argument("--num_workers", type=int, default=8)

    # optimizer
    p.add_argument("--Algorithm", type=str, default="ADAMW")  # you said you'll use Adam
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--theta", type=float, default=0.9)
    p.add_argument("--zeta", type=float, default=0.999)
    p.add_argument("--weight_decay", type=float, default=1e-4)

    # training
    p.add_argument("--epoch", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--eval_batch_size", type=int, default=8192)
    p.add_argument("--rand_seed", type=int, default=125025)
    p.add_argument("--max_iter", type=int, default=-1)

    # lr schedule
    p.add_argument("--no_lr_decay", action="store_true")
    p.add_argument("--lr_decay_gamma", type=float, default=0.1)
    # p.add_argument("--lr_decay_epochs", type=int, nargs="+", default=[41, 71, 91])
    p.add_argument("--lr_decay_epochs", type=int, nargs="+", default=[10, 20])

    # model
    p.add_argument("--d_model", type=int, default=192)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)

    return p.parse_args()


if __name__ == "__main__":
    args = parse()
    print(args)
    args.gpu = args.gpu.split(",")
    train(args)
