import argparse
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.registry import add_model_args

    
def parse():
    parser = argparse.ArgumentParser(description='Reconstruct FastMRI challenge data with a registered model',
                                    formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-g', '--GPU_NUM', type=int, default=0, help='GPU number to allocate')
    parser.add_argument('-b', '--batch-size', type=int, default=1, help='Batch size')
    parser.add_argument('-n', '--net_name', type=Path, default='e2e_varnet', help='Name of network')
    parser.add_argument('-p', '--path_data', type=Path, default='../Data/leaderboard/', help='Directory of test data')

    add_model_args(parser)
    parser.add_argument("--input_key", type=str, default='kspace', help='Name of input key')

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse()
    result_root = Path('../result') / args.net_name
    args.exp_dir = result_root / 'checkpoints'
    from engine.reconstructor import forward

    # acc4
    args.data_path = args.path_data / "acc4"
    args.forward_dir = result_root / 'reconstructions_leaderboard' / "acc4"
    print(args.forward_dir)
    start_acc4 = time.time()
    forward(args)
    time_acc4 = time.time() - start_acc4

    # acc8
    args.data_path = args.path_data / "acc8"
    args.forward_dir = result_root / 'reconstructions_leaderboard' / "acc8"
    print(args.forward_dir)
    start_acc8 = time.time()
    forward(args)
    time_acc8 = time.time() - start_acc8

    print(f'Reconstruction Time (acc4): {time_acc4:.2f}s')
    print(f'Reconstruction Time (acc8): {time_acc8:.2f}s')
    print(f'Total Reconstruction Time : {time_acc4 + time_acc8:.2f}s')
    print('Done!')
