import os
import argparse
import numpy as np

import torch
import torch.nn as nn
from tensorboardX import SummaryWriter

import optimizer
import lion_pytorch


def freeze_bn(m):
    # Freeze BatchNorm running stats (keep BN layers in eval mode)
    # This must be applied AFTER model.train() each epoch, otherwise it gets overwritten.
    if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        m.eval()
        # If you also want to freeze BN affine params (gamma/beta), uncomment:
        # for p in m.parameters():
        #     p.requires_grad_(False)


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
# Data: UCR TSV loader
# -----------------------------
def _read_ucr_tsv(path: str):
    """
    UCR .tsv: each row: label \t v1 \t v2 ... \t vT
    Returns:
        X: float32 [N, T]
        y_raw: float64 [N] (raw labels, often ints but stored as float)
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Cannot find: {path}")

    # genfromtxt is more tolerant (e.g., stray spaces / missing)
    data = np.genfromtxt(path, delimiter="\t", dtype=np.float32)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.shape[1] < 2:
        raise RuntimeError(f"Unexpected TSV shape from {path}: {data.shape}")

    y_raw = data[:, 0].astype(np.float64)
    X = data[:, 1:].astype(np.float32)

    # Handle NaNs if any
    if np.isnan(X).any():
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    return X, y_raw


def load_ucr_dataset(root: str, dataset_name: str):
    """
    Expect directory:
      root/<dataset_name>/<dataset_name>_TRAIN.tsv
      root/<dataset_name>/<dataset_name>_TEST.tsv

    Returns:
      X_train, y_train, X_test, y_test  (labels remapped to 0..C-1)
    """
    base_dir = os.path.join(root, dataset_name)
    train_path = os.path.join(base_dir, f"{dataset_name}_TRAIN.tsv")
    test_path = os.path.join(base_dir, f"{dataset_name}_TEST.tsv")

    # fallback: if user points root directly to dataset folder
    if not os.path.isfile(train_path):
        train_path = os.path.join(root, f"{dataset_name}_TRAIN.tsv")
        test_path = os.path.join(root, f"{dataset_name}_TEST.tsv")

    X_train, y_train_raw = _read_ucr_tsv(train_path)
    X_test, y_test_raw = _read_ucr_tsv(test_path)

    # Map raw labels -> 0..C-1 (robust to labels like {-1,1} or {1,2,4,...})
    all_labels = np.unique(np.concatenate([y_train_raw, y_test_raw], axis=0))
    label_to_idx = {lab: i for i, lab in enumerate(all_labels)}
    y_train = np.vectorize(label_to_idx.get)(y_train_raw).astype(np.int64)
    y_test = np.vectorize(label_to_idx.get)(y_test_raw).astype(np.int64)

    return X_train, y_train, X_test, y_test


class UCRDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, znorm=True, eps=1e-6):
        self.X = np.asarray(X, dtype=np.float32)  # [N,T]
        self.y = np.asarray(y, dtype=np.int64)
        self.znorm = znorm
        self.eps = eps

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = self.X[idx]  # [T]
        if self.znorm:
            mu = x.mean(dtype=np.float32)
            std = x.std(dtype=np.float32)
            if std < self.eps:
                std = 1.0
            x = (x - mu) / std
        x = torch.from_numpy(x).float().unsqueeze(0)  # [1,T]
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y


# -----------------------------
# Model: InceptionTime (1D CNN)
# -----------------------------
def _conv1d_same(in_ch, out_ch, kernel_size, bias=False):
    # use odd kernel sizes to keep exact "same" with symmetric padding
    pad = (kernel_size - 1) // 2
    return nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, bias=bias)


class InceptionModule(nn.Module):
    """
    Inception module for 1D signals:
      (optional) bottleneck 1x1 -> parallel convs with different kernel sizes + maxpool branch
      concat -> BN -> ReLU
    """
    def __init__(self, in_channels, nb_filters=32, kernel_size=41, bottleneck_channels=32, use_bottleneck=True):
        super().__init__()
        assert kernel_size % 2 == 1, "Please use an odd kernel_size for true 'same' padding."

        self.use_bottleneck = use_bottleneck and (in_channels > 1)
        if self.use_bottleneck:
            self.bottleneck = nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1, bias=False)
            conv_in = bottleneck_channels
        else:
            self.bottleneck = None
            conv_in = in_channels

        ks1 = kernel_size
        ks2 = max(3, kernel_size // 2)
        ks3 = max(3, kernel_size // 4)
        # make them odd too
        if ks2 % 2 == 0:
            ks2 += 1
        if ks3 % 2 == 0:
            ks3 += 1

        self.conv1 = _conv1d_same(conv_in, nb_filters, ks1, bias=False)
        self.conv2 = _conv1d_same(conv_in, nb_filters, ks2, bias=False)
        self.conv3 = _conv1d_same(conv_in, nb_filters, ks3, bias=False)

        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.conv_pool = nn.Conv1d(in_channels, nb_filters, kernel_size=1, bias=False)

        self.bn = nn.BatchNorm1d(nb_filters * 4)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: [B,C,T]
        if self.bottleneck is not None:
            z = self.bottleneck(x)
        else:
            z = x

        y1 = self.conv1(z)
        y2 = self.conv2(z)
        y3 = self.conv3(z)
        y4 = self.conv_pool(self.maxpool(x))

        y = torch.cat([y1, y2, y3, y4], dim=1)  # [B,4*nb_filters,T]
        y = self.bn(y)
        y = self.relu(y)
        return y


class InceptionBlock(nn.Module):
    """
    Stack of Inception modules with optional residual every 3 modules (InceptionTime style).
    """
    def __init__(self, in_channels, nb_filters=32, kernel_size=41, depth=6, use_residual=True):
        super().__init__()
        self.depth = depth
        self.use_residual = use_residual

        modules = []
        ch = in_channels
        for i in range(depth):
            modules.append(InceptionModule(ch, nb_filters=nb_filters, kernel_size=kernel_size))
            ch = 4 * nb_filters
        self.modules_list = nn.ModuleList(modules)

        # residual connections every 3 modules
        if self.use_residual:
            self.res_convs = nn.ModuleList()
            self.res_bns = nn.ModuleList()
            # residual starts at module indices 2,5,8,...
            for _ in range(2, depth, 3):
                self.res_convs.append(nn.Conv1d(in_channels, 4 * nb_filters, kernel_size=1, bias=False))
                self.res_bns.append(nn.BatchNorm1d(4 * nb_filters))
                in_channels = 4 * nb_filters  # next residual input channels

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: [B,C,T]
        res_i = 0
        res_in = x
        for i, m in enumerate(self.modules_list):
            x = m(x)
            if self.use_residual and (i % 3 == 2):
                shortcut = self.res_convs[res_i](res_in)
                shortcut = self.res_bns[res_i](shortcut)
                x = self.relu(x + shortcut)
                res_i += 1
                res_in = x
        return x


class InceptionTime(nn.Module):
    def __init__(self, in_channels, n_classes, nb_filters=32, kernel_size=41, depth=6, dropout=0.0):
        super().__init__()
        self.block = InceptionBlock(
            in_channels=in_channels,
            nb_filters=nb_filters,
            kernel_size=kernel_size,
            depth=depth,
            use_residual=True,
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Linear(4 * nb_filters, n_classes)

    def forward(self, x):
        # x: [B,1,T]
        x = self.block(x)                 # [B,4F,T]
        x = self.gap(x).squeeze(-1)       # [B,4F]
        x = self.drop(x)
        return self.head(x)


def train(args):
    device = torch.device(f"cuda:{args.gpu[0]}") if torch.cuda.is_available() else torch.device("cpu")
    print("device:", device)

    np.random.seed(args.rand_seed)
    torch.manual_seed(args.rand_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.rand_seed)

    # ---- load data ----
    X_train, y_train, X_test, y_test = load_ucr_dataset(
        root=args.data_root, dataset_name=args.ucr_name
    )
    n_classes = int(max(y_train.max(), y_test.max()) + 1)
    series_len = X_train.shape[1]
    print(f"[UCR] {args.ucr_name}: train={len(y_train)}, test={len(y_test)}, T={series_len}, C={n_classes}")

    trainset = UCRDataset(X_train, y_train, znorm=(not args.no_znorm))
    testset = UCRDataset(X_test, y_test, znorm=(not args.no_znorm))

    trainloader = make_loader(trainset, args.batch_size, True, args.num_workers)
    testloader = make_loader(testset, args.eval_batch_size, False, args.num_workers)

    topk = (1, 5) if n_classes >= 5 else (1,)
    criterion = nn.CrossEntropyLoss()

    # ---- model ----
    model = InceptionTime(
        in_channels=1,
        n_classes=n_classes,
        nb_filters=args.nb_filters,
        kernel_size=args.kernel_size,
        depth=args.depth,
        dropout=args.dropout,
    ).to(device)

    os.makedirs(args.log_dir, exist_ok=True)
    task_name = (
        f"data-UCR_{args.ucr_name}_model-InceptionTime_T{series_len}_C{n_classes}_"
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
        optim = optimizer.Ada2m(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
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
        optim = torch.optim.SGD(
            model.parameters(), lr=args.lr, momentum=args.theta, weight_decay=args.weight_decay
        )
    else:
        print("NOT Implement!")
        writer.close()
        return 0

    current_lr = args.lr
    set_lr(optim, current_lr)

    step = 0
    for epoch in range(args.epoch):
        epoch_idx = epoch + 1

        if (not args.no_lr_decay) and epoch_idx in args.lr_decay_epochs:
            current_lr *= args.lr_decay_gamma
            set_lr(optim, current_lr)
            print(f"[LR DECAY] epoch={epoch_idx}, lr -> {current_lr}")

        model.train()

        # Freeze BN after calling model.train(), otherwise BN will be set back to train mode.
        if args.freeze_bn and epoch_idx >= args.freeze_bn_epoch:
            model.apply(freeze_bn)

        train_loss_sum = 0.0
        train_batches = 0
        correct1_sum = 0.0
        total_sum = 0

        for x, y in trainloader:
            step += 1
            x = x.to(device, non_blocking=True)  # [B,1,T]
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

    # data (UCR)
    p.add_argument("--data_root", type=str, default="UCR/UCRArchive_2018")
    p.add_argument("--ucr_name", type=str, default="ECG200")
    p.add_argument("--no_znorm", action="store_true")
    p.add_argument("--num_workers", type=int, default=8)

    # optimizer
    p.add_argument("--Algorithm", type=str, default="ADAMW")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--theta", type=float, default=0.9)
    p.add_argument("--zeta", type=float, default=0.999)
    p.add_argument("--weight_decay", type=float, default=1e-4)

    # training
    p.add_argument("--epoch", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_batch_size", type=int, default=256)
    p.add_argument("--rand_seed", type=int, default=125025)
    p.add_argument("--max_iter", type=int, default=-1)

    # lr schedule
    p.add_argument("--no_lr_decay", action="store_true")
    p.add_argument("--lr_decay_gamma", type=float, default=0.1)
    p.add_argument("--lr_decay_epochs", type=int, nargs="+", default=[11, 21])

    # model (InceptionTime)
    p.add_argument("--nb_filters", type=int, default=32)
    p.add_argument("--kernel_size", type=int, default=41)  # use odd for true same padding
    p.add_argument("--depth", type=int, default=8)         # number of inception modules
    p.add_argument("--dropout", type=float, default=0.5)

    # BN freeze (to reduce test acc jitter)
    p.add_argument("--freeze_bn", action="store_true")
    p.add_argument("--freeze_bn_epoch", type=int, default=0)  # 0: freeze from the start

    return p.parse_args()


if __name__ == "__main__":
    args = parse()
    print(args)
    args.gpu = args.gpu.split(",")
    train(args)
