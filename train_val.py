import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import torchvision.models as models  # (unused, keep for compatibility)
import torch.distributed as dist     # (unused, keep for compatibility)
from torch.multiprocessing import Process  # (unused, keep for compatibility)
import os
from tensorboardX import SummaryWriter
import argparse
import torch.nn as nn
import math
import time
import optimizer
import resnet
import models
from models import vgg16_bn, resnet18  # (resnet18 unused if you use resnet.resnet18)
import copy  # (no longer used for test deepcopy)
import lion_pytorch
from models import vit_cifar10

################################## define norm
def compute_norm(parameters):
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    total = 0.0
    for p in parameters:
        if p is None:
            continue
        total += p.detach().norm(2).item() ** 2
    return total ** 0.5
################################## define norm


def set_lr(optim, lr):
    for group in optim.param_groups:
        group['lr'] = lr


def accuracy_topk(output, target, topk=(1, 5)):
    """Return [acc@k] as fractions (0~1)."""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)  # [B, maxk]
        pred = pred.t()                                                # [maxk, B]
        correct = pred.eq(target.view(1, -1).expand_as(pred))          # [maxk, B]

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
    )


def evaluate(model, testloader, criterion, device):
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

            acc1, acc5 = accuracy_topk(logits, ty, topk=(1, 5))
            bs = ty.size(0)

            correct1_sum += acc1 * bs
            correct5_sum += acc5 * bs
            total += bs
            total_loss += tloss.item()

    test_acc1 = correct1_sum / max(1, total)
    test_acc5 = correct5_sum / max(1, total)
    avg_test_loss = total_loss / max(1, total_step)
    return avg_test_loss, test_acc1, test_acc5


def train(args):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.507, 0.487, 0.441], std=[0.267, 0.256, 0.276])
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.507, 0.487, 0.441], std=[0.267, 0.256, 0.276])
    ])

    device = torch.device(f"cuda:{args.gpu[0]}") if torch.cuda.is_available() else torch.device("cpu")
    print("max_iter:", args.max_iter)

    # os.makedirs(args.log_dir, exist_ok=True)
    # task_name = f'lr-{args.lr}_theta-{args.theta}_zeta-{args.zeta}_alg-{args.Algorithm}/'
    # writer = SummaryWriter(log_dir=os.path.join(args.log_dir, task_name))

    np.random.seed(args.rand_seed)
    torch.manual_seed(args.rand_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.rand_seed)

    ########### CIFAR10
    trainset = torchvision.datasets.CIFAR10(
        root='/ssd/datasets/cifar/',
        train=True,
        download=True,
        transform=transform_train
    )
    trainloader = make_loader(
        trainset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=min(4, args.batch_size)
    )

    testset = torchvision.datasets.CIFAR10(
        root='/ssd/datasets/cifar/',
        train=False,
        download=True,
        transform=transform_test
    )
    testloader = make_loader(
        testset,
        batch_size=100,
        shuffle=False,
        num_workers=8
    )

    criterion = nn.CrossEntropyLoss()

    # model choice
    # model = resnet.resnet18()
    model = models.preresnet20(num_classes=10)
    # model = vit_cifar10(
    #     patch_size=4,     # CIFAR10常用 4 或 8
    #     embed_dim=384,    # 论文/常见配置：384
    #     depth=10,         # 12层
    #     num_heads=6,      # 6头
    #     drop_rate=0.0,
    #     attn_drop_rate=0.0,
    #     drop_path_rate=0.0,
    # ).cuda()
    # model = vgg16_bn()
    model = model.to(device)
    os.makedirs(args.log_dir, exist_ok=True)
    task_name = (
        f"data-{trainset.__class__.__name__}_"
        f"model-{model.__class__.__name__}_"
        f"lr-{args.lr}_theta-{args.theta}_zeta-{args.zeta}_alg-{args.Algorithm}/"
    )
    writer = SummaryWriter(log_dir=os.path.join(args.log_dir, task_name))


    # optimizer choice
    if args.Algorithm == "QHMAdam":
        optim = optimizer.QHMAdam(model.parameters(), lr=args.lr,
                                   weight_decay=args.weight_decay)
    elif args.Algorithm == "SHB":
        optim = optimizer.SHB(model.parameters(), lr=args.lr, theta=args.theta,
                              weight_decay=args.weight_decay)
    elif args.Algorithm == "Ada2m":
        optim = optimizer.Ada2m(model.parameters(), lr=args.lr, 
                                  weight_decay=args.weight_decay)
    elif args.Algorithm == "QHM":
        optim = optimizer.QHM( model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
            theta=args.theta, zeta=args.zeta)
    elif args.Algorithm == "ADAMW":
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(args.theta, args.zeta),
                                  weight_decay=args.weight_decay)
    elif args.Algorithm == "LION":
        optim = lion_pytorch.Lion(model.parameters(), lr=args.lr,
                                  betas=(args.theta, args.zeta),
                                  weight_decay=args.weight_decay)

    elif args.Algorithm == "ASHB":
        optim = optimizer.ASHB(model.parameters(), lr=args.lr,
                                weight_decay=args.weight_decay)
    elif args.Algorithm == "SGDM":
        optim = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.theta,
                                weight_decay=args.weight_decay)
    else:
        print("NOT Implement!")
        writer.close()
        return 0

    # epoch-based LR schedule: at epoch 81, 121, 161 multiply by 0.1 (1-based)
    current_lr = args.lr
    set_lr(optim, current_lr)

    step = 0

    for epoch in range(args.epoch):
        epoch_idx = epoch + 1
    
        # LR decay at epoch 80, 120, 160 (1-based)
        if epoch_idx in [60, 80]:
            current_lr *= 0.1
            set_lr(optim, current_lr)
            print(f"[LR DECAY] epoch={epoch_idx}, lr -> {current_lr}")

        if step >= args.max_iter:
            break

        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        # >>> ADD
        correct1_sum = 0.0
        total_sum = 0
        # <<< ADD

        for x, y in trainloader:
            if step >= args.max_iter:
                break

            step += 1
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optim.zero_grad(set_to_none=True)

            # some custom optimizers require prev_step()
            if args.Algorithm in ["QHMAdam",  "SHB", "QHM", "NQHM", "Ada2m",  "ASHB", "SGDM"]:
                if hasattr(optim, "prev_step"):
                    optim.prev_step()

            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optim.step()

            train_loss_sum += loss.item()
            train_batches += 1

            # >>> ADD: accumulate training top1 accuracy
            with torch.no_grad():
                pred = logits.argmax(dim=1)
                correct1_sum += (pred == y).float().sum().item()
                total_sum += y.size(0)
            # <<< ADD


        if train_batches == 0:
            break

        avg_train_loss = train_loss_sum / train_batches

        # >>> ADD
        train_acc1 = correct1_sum / max(1, total_sum)
        # <<< ADD

        # Evaluate once per epoch
        avg_test_loss, test_acc1, test_acc5 = evaluate(model, testloader, criterion, device)

        # Log once per epoch (x-axis = epoch)
        writer.add_scalar('train_loss', avg_train_loss, epoch_idx)
        writer.add_scalar('train_acc_top1', train_acc1, epoch_idx)
        writer.add_scalar('test_loss', avg_test_loss, epoch_idx)
        writer.add_scalar('test_acc_top1', test_acc1, epoch_idx)
        writer.add_scalar('test_acc_top5', test_acc5, epoch_idx)
        writer.add_scalar('lr', optim.param_groups[0]['lr'], epoch_idx)

        # print(
        #     "epoch:", epoch_idx,
        #     " step:", step,
        #     " train_loss:", avg_train_loss,
        #     " train_top1:", train_acc1,
        #     " test_loss:", avg_test_loss,
        #     " top1:", test_acc1,
        #     " top5:", test_acc5,
        #     " lr:", optim.param_groups[0]['lr'],
        #     " beta:", optim.param_groups[0]['beta']
        # )


        group0 = optim.param_groups[0]

        # 统一抓“当前 beta”（优先 group，其次 state）
        beta_val = group0.get('beta', None)

        if beta_val is None and 'betas' in group0:      # Adam/Lion
            beta_val = group0['betas'][0]

        if beta_val is None and 'momentum' in group0:   # SGD
            beta_val = group0['momentum']

        if beta_val is None:                            # Ada2m 之类自定义：试着从 state 里捞
            st = next(iter(optim.state.values()), {})
            if isinstance(st, dict):
                # 这里列几个常见命名，你之后如果看到 state key 不是这些，再加一项即可
                if 'beta' in st:
                    beta_val = st['beta']
                elif 'beta_t' in st:
                    beta_val = st['beta_t']
                elif 'betas' in st and st['betas'] is not None:
                    beta_val = st['betas'][0]

        print(
            "epoch:", epoch_idx,
            " step:", step,
            " train_loss:", avg_train_loss,
            " train_top1:", train_acc1,
            " test_loss:", avg_test_loss,
            " top1:", test_acc1,
            " top5:", test_acc5,
            " lr:", group0['lr'],
            " beta:", beta_val
        )



    torch.save(model.state_dict(), args.filename)
    writer.close()
    return 0


def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, default=1)
    parser.add_argument('--gpu', type=str, default="0")
    parser.add_argument("--filename", type=str, default="model.pth")
    parser.add_argument("--log_dir", type=str, default="logs/")

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--theta", type=float, default=0.9)
    parser.add_argument("--zeta", type=float, default=0.99)

    parser.add_argument("--Algorithm", type=str, default="ASIGNSGD")

    parser.add_argument("--epoch", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--rand_seed", type=int, default=125025)
    parser.add_argument("--max_iter", type=int, default=78202)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse()
    print(args)
    args.gpu = args.gpu.split(',')
    train(args)
