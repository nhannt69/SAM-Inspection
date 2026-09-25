import argparse
import os
from datetime import datetime

import torch
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader

from config.config import setting_config
from src.dataset import ChipAreasDataset, VoidDefectsDataset
from src.engine import train_one_epoch, val_one_epoch, test_one_epoch
from src.model import build_model
from src.utils import get_logger, log_config_info, set_seed, get_optimizer, get_scheduler

TASKS = {
    "void": (VoidDefectsDataset, "data/void_defects"),
    "chip_area": (ChipAreasDataset, "data/chip_area"),
}


def main(config, dataset_cls):
    print('#----------Creating logger----------#')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    outputs = os.path.join(config.work_dir, 'outputs')
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(outputs, exist_ok=True)

    logger = get_logger('train', log_dir)
    writer = SummaryWriter(os.path.join(config.work_dir, 'summary'))
    log_config_info(config, logger)

    print('#----------GPU init----------#')
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    set_seed(config.seed)
    torch.cuda.empty_cache()

    print('#----------Preparing dataset----------#')
    train_dataset = dataset_cls(config.data_path, config, train=True)
    train_loader = DataLoader(train_dataset,
                              batch_size=config.batch_size,
                              shuffle=True,
                              pin_memory=True,
                              num_workers=config.num_workers)
    val_dataset = dataset_cls(config.data_path, config, train=False)
    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            pin_memory=True,
                            num_workers=config.num_workers,
                            drop_last=True)

    print('#----------Preparing model----------#')
    model = build_model(encoder_weights="imagenet").cuda()

    print('#----------Preparing loss, opt, sch----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)

    min_loss = 999
    start_epoch = 1
    min_epoch = 1

    if os.path.exists(resume_model):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        min_loss, min_epoch, loss = checkpoint['min_loss'], checkpoint['min_epoch'], checkpoint['loss']

        log_info = f'resuming model from {resume_model}. resume_epoch: {saved_epoch}, min_loss: {min_loss:.4f}, min_epoch: {min_epoch}, loss: {loss:.4f}'
        logger.info(log_info)

    step = 0
    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):
        print(f'epoch: {epoch}')
        torch.cuda.empty_cache()

        step = train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            scheduler,
            epoch,
            step,
            logger,
            config,
            writer
        )
        loss = val_one_epoch(
            val_loader,
            model,
            criterion,
            epoch,
            logger,
            config
        )
        print(f'epoch: {epoch} step: {step} loss: {loss:.4f}')
        if loss < min_loss:
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
            min_loss = loss
            min_epoch = epoch

        torch.save(
            {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'loss': loss,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, os.path.join(checkpoint_dir, 'latest.pth'))

    best_path = os.path.join(checkpoint_dir, 'best.pth')
    if os.path.exists(best_path):
        print('#----------Testing----------#')
        best_weight = torch.load(best_path, map_location=torch.device('cpu'))
        model.load_state_dict(best_weight)
        test_one_epoch(
            val_loader,
            model,
            criterion,
            logger,
            config,
        )
        os.rename(
            best_path,
            os.path.join(checkpoint_dir, f'best-epoch{min_epoch}-loss{min_loss:.4f}.pth')
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Train U-Net (ResNet50 + scSE) for power semiconductor segmentation.")
    parser.add_argument("--task", required=True, choices=TASKS.keys(), help="void: void defects, chip_area: chip regions")
    parser.add_argument("--data-path", help="dataset root with train/ and valid/ subfolders (default: data/<task>)")
    parser.add_argument("--work-dir", help="output dir for logs/checkpoints (default: results/<task>_<timestamp>/)")
    parser.add_argument("--epochs", type=int, help="override config.epochs")
    parser.add_argument("--batch-size", type=int, help="override config.batch_size")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    dataset_cls, default_data_path = TASKS[args.task]

    config = setting_config
    config.data_path = args.data_path or default_data_path
    config.work_dir = args.work_dir or os.path.join(
        "results", f"{args.task}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size

    main(config, dataset_cls)
