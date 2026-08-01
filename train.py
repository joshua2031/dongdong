import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.registry import add_model_args


def parse():
    parser = argparse.ArgumentParser(description='Train an MRI reconstruction model on FastMRI challenge data',
                                    formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-g', '--GPU-NUM', type=int, default=0, help='GPU number to allocate')
    parser.add_argument('-b', '--batch-size', type=int, default=1, help='Batch size')
    parser.add_argument('-e', '--num-epochs', type=int, default=1, help='Number of epochs')
    parser.add_argument('-l', '--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--min-lr', type=float, default=1e-6, help='Minimum learning rate for cosine scheduler')
    parser.add_argument('--warmup-epochs', type=int, default=0, help='Linear LR warmup epochs before cosine anneal')
    parser.add_argument('--warmup-start-lr', type=float, default=None, help='LR at the start of warmup (defaults to --min-lr)')
    parser.add_argument(
        '--lr-scheduler',
        type=str,
        default='none',
        choices=['none', 'cosine'],
        help='Learning rate scheduler',
    )
    parser.add_argument('-r', '--report-interval', type=int, default=500, help='Report interval')
    parser.add_argument('-n', '--net-name', type=Path, default='e2e_varnet', help='Name of network')
    parser.add_argument('-t', '--data-path-train', type=Path, default='../Data/train/', help='Directory of train data')
    parser.add_argument('-v', '--data-path-val', type=Path, default='../Data/val/', help='Directory of validation data')
    parser.add_argument('--accum-steps', type=int, default=1, help='Number of micro-batches to accumulate before optimizer step')
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoints/model.pt if it exists')
    parser.add_argument('--fork-from', type=str, default=None, help='Full checkpoint used to fork a new run while preserving model, optimizer, scheduler, and epoch. Local --resume takes precedence after the forked run has its own model.pt.')
    parser.add_argument('--fork-epoch', type=int, default=None, help='Require --fork-from to contain this completed epoch (guards accidental branching from an interrupted base)')
    parser.add_argument('--init-from', type=str, default=None, help='Checkpoint to initialise model WEIGHTS from (fresh optimizer/scheduler/epoch). For MoE fine-tuning off a base model. Ignored when --resume finds an existing checkpoint.')
    parser.add_argument('--lr-scheduler-epochs', type=int, default=None, help='LR schedule horizon, independent of --num-epochs. Use 50 with -e 30 to stop the base at epoch 30 while preserving a 50-epoch cosine schedule for expert forks.')
    parser.add_argument('--data-acceleration', type=str, default='all', choices=['all', 'acc4', 'acc8'], help='Use all files or only one acceleration factor for both train and validation')
    parser.add_argument('--no-val', action='store_true', help='Disable validation and fold the val set into training (train+val); best_model.pt is kept == the latest completed epoch')
    parser.add_argument('--max-grad-norm', type=float, default=1.0, help='Max grad norm for gradient clipping (0 disables)')
    parser.add_argument('--weight-decay', type=float, default=0.0, help='AdamW weight decay (e.g. 1e-2 for PromptMR)')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader worker processes (>0 enables pin_memory + persistent_workers)')

    add_model_args(parser)
    parser.add_argument('--full-ssim-weight', type=float, default=1.0, help='Foreground full-SSIM loss weight')
    parser.add_argument('--bbox-ssim-weight', type=float, default=1.0, help='Bounding-box SSIM loss weight')
    parser.add_argument('--l1-weight', type=float, default=0.05, help='Small normalized L1 stabilizer weight')
    parser.add_argument('--bbox-l1-boost', type=float, default=3.0, help='Extra L1 weight inside lesion bounding boxes')
    # MRAugment (physics-based augmentation; applies to train only, needs fully-sampled k-space)
    parser.add_argument('--aug-on', action='store_true', help='Enable MRAugment')
    parser.add_argument('--aug-schedule', type=str, default='exp', choices=['constant', 'ramp', 'exp'], help='Augmentation probability schedule')
    parser.add_argument('--aug-schedule-epochs', type=int, default=None, help='Global MRAugment schedule horizon, independent of --num-epochs')
    parser.add_argument('--aug-delay', type=int, default=0, help='Epochs at p=0 before augmentation ramps up')
    parser.add_argument('--aug-strength', type=float, default=0.55, help='Max augmentation probability p_max')
    parser.add_argument('--aug-exp-decay', type=float, default=5.0, help='Exp-schedule decay coefficient c')
    parser.add_argument('--aug-bbox-retries', type=int, default=8, help='Maximum cheap bbox-only transform attempts before keeping an annotated sample unaugmented')
    parser.add_argument('--input-key', type=str, default='kspace', help='Name of input key')
    parser.add_argument('--target-key', type=str, default='image_label', help='Name of target key')
    parser.add_argument('--max-key', type=str, default='max', help='Name of max key in attributes')
    parser.add_argument('--seed', type=int, default=430, help='Fix random seed')

    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse()
    
    # fix seed
    if args.seed is not None:
        from common.utils import seed_fix

        seed_fix(args.seed)

    result_root = Path('../result') / args.net_name
    args.exp_dir = result_root / 'checkpoints'
    args.val_dir = result_root / 'reconstructions_val'
    args.main_dir = result_root / Path(__file__).name
    args.val_loss_dir = result_root

    args.exp_dir.mkdir(parents=True, exist_ok=True)
    args.val_dir.mkdir(parents=True, exist_ok=True)

    from engine.trainer import train

    train(args)
