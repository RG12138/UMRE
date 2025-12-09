import argparse
import torch

from data import get_dataloader
from models import get_model
import logging
from process import *
from loss import *
import torch.optim as optim
import os
from tensorboardX import SummaryWriter


def parse_args():
    parser = argparse.ArgumentParser(description="Training Entry Point")

    parser.add_argument("--dataset", type=str, default="Kuairand", help="Dataset name")
    parser.add_argument(
        "--data_path", type=str, default="Kuairand", help="Dataset name"
    )
    parser.add_argument("--model", type=str, default="mlp", help="Model name")
    parser.add_argument("--lossname", type=str, default="BPRLoss", help="Model name")
    parser.add_argument("--batch_size", type=int, default=512, help="Batch size") #512
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=3e-5, help="weight decay")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--patience", type=int, default=10, help="early stop epoch")
    parser.add_argument("--umnn", action="store_true")
    parser.add_argument(
        "--save_path",
        type=str,
        default="./checkpoint/",
        help="best model checkpoint save path",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use",
    )
    args = parser.parse_args()
    args.save_path = os.path.join(
        args.save_path, args.dataset, args.model, args.lossname
    )
    date_str = datetime.now().strftime("%Y-%m-%d-%H-%M")
    args.save_path = Path(args.save_path) / date_str / "best_model.pth"
    args.model_path = args.save_path
    args.log_interval = 1
    return args


def setup_logger(args):
    log_dir = os.path.join("./logs", args.dataset, args.model, args.lossname)
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M")
    log_filename = f"{timestamp}.log"
    log_path = os.path.join(log_dir, log_filename)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )

    return log_path


def main():
    args = parse_args()
    log_file = setup_logger(args)
    logging.info("=" * 50)
    logging.info("Training Configuration:")
    logging.info(f"Device           : {args.device}")
    logging.info(f"Dataset          : {args.dataset}")
    logging.info(f"Data Path        : {args.data_path}")
    logging.info(f"Model            : {args.model}")
    logging.info(f"Loss Function    : {args.lossname}")
    logging.info(f"Batch Size       : {args.batch_size}")
    logging.info(f"Learning Rate    : {args.lr}")
    logging.info(f"Weight Decay     : {args.weight_decay}")
    logging.info(f"Epochs           : {args.epochs}")
    logging.info(f"Patience         : {args.patience}")
    logging.info(f"Save Path        : {args.save_path}")
    logging.info(f"Log File         : {log_file}")
    logging.info(f"UMNN transformed         : {args.umnn}")
    logging.info("=" * 50)
    # print(f"Using device: {args.device}")
    # print(f"Loading dataset: {args.dataset}")
    train_loader, val_loader, test_loader = get_dataloader(
        args.dataset, args.data_path, args.batch_size
    )

    # print(f"Loading model: {args.model}")
    model = get_model(args.model, args)
    # model = torch.nn.DataParallel(model)
    model = model.to(args.device)
    criterion = get_loss_fn(args.lossname)

    # test
    '''
    # args.model_path = "/home/xuzhengrui/UMNN_IntEL/umnn_intel/src/checkpoint/Kuairand/UMER/MSELoss/2025-07-22-22-06/best_model.pth"
    args.model_path = "/home/xuzhengrui/UMNN_IntEL/umnn_intel/src/checkpoint/Kuairand/UMER/MSELoss/2025-08-29-11-58/best_model.pth"
    model.load_state_dict(torch.load(args.model_path))
    model.eval()
    evaluate(model, test_loader, criterion, args, [3, 5, 10])
    import pdb

    pdb.set_trace()
    '''
    

    # train
    optimizer = optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # 创建一个日志目录
    writer = SummaryWriter(log_dir="./tensorboard/exp_pareto_1")
    train_model(
        model, criterion, optimizer, train_loader, val_loader, test_loader, writer, args
    )


if __name__ == "__main__":
    main()
