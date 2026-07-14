import numpy as np
import torch

from collections import defaultdict
from common.utils import save_reconstructions
from data.load_data import create_data_loaders
from model.registry import build_model

def test(args, model, data_loader):
    model.eval()
    device = next(model.parameters()).device
    reconstructions = defaultdict(dict)
    
    with torch.no_grad():
        for (mask, kspace, _, _, _, _, fnames, slices) in data_loader:
            kspace = kspace.to(device=device, non_blocking=True)
            mask = mask.to(device=device, non_blocking=True)
            output = model(kspace, mask)

            for i in range(output.shape[0]):
                reconstructions[fnames[i]][int(slices[i])] = output[i].cpu().numpy()

    for fname in reconstructions:
        reconstructions[fname] = np.stack(
            [out for _, out in sorted(reconstructions[fname].items())]
        )
    return reconstructions, None


def forward(args):

    device = torch.device(f'cuda:{args.GPU_NUM}' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
        print ('Current cuda device ', torch.cuda.current_device())
    else:
        print('Current device: CPU')

    model = build_model(args)
    model.to(device=device)
    
    checkpoint = torch.load(args.exp_dir / 'best_model.pt', map_location='cpu', weights_only=False)
    best_val_loss = checkpoint['best_val_loss']
    if hasattr(best_val_loss, "item"):
        best_val_loss = best_val_loss.item()
    print(checkpoint['epoch'], best_val_loss)
    model.load_state_dict(checkpoint['model'])
    
    forward_loader = create_data_loaders(data_path = args.data_path, args = args, isforward = True)
    reconstructions, inputs = test(args, model, forward_loader)
    save_reconstructions(reconstructions, args.forward_dir, inputs=inputs)
