import os
import glob
import torch
import scipy.io as sio
import numpy as np
from torch.utils.data import Dataset, DataLoader
from Model_SCALMU import SCALMU 
from scipy.io import savemat
from scipy.ndimage import gaussian_filter, zoom
import matplotlib.pyplot as plt
import argparse
from DL_generator import creat_DL
from PR_blindnet import blind_net, build_PSF
#from plot_PR_CNMF import plot_PR_comparison


# ======== Dataset personnalisé ========
class FusionDataset_DL(Dataset):
    def __init__(self, folder_path, P, R):
        self.files = sorted(glob.glob(os.path.join(folder_path, '*.mat')))
        self.P = P
        self.R = R

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = sio.loadmat(self.files[idx])
        Z = data['Z']  # (B_h, N_m)
        X = np.matmul(Z, self.P.T)
        Y = np.matmul(self.R, Z)
        X = torch.tensor(X, dtype=torch.float32)
        Y = torch.tensor(Y, dtype=torch.float32)
        Z = torch.tensor(Z, dtype=torch.float32)

        return X, Y, Z

class FusionDataset_RS(Dataset):
    def __init__(self, folder_path):
        self.files = sorted(glob.glob(os.path.join(folder_path, '*.mat')))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = sio.loadmat(self.files[idx])
        X = data['X']  # (B_h, N_h)
        Y = data['Y']  # (B_m, N_m)

        X = torch.tensor(X, dtype=torch.float32)
        Y = torch.tensor(Y, dtype=torch.float32)

        return X, Y


def get_avg_grad(model, name_filter=""):
    grads = []
    for name, param in model.named_parameters():
        if name_filter in name and param.grad is not None:
            grads.append(param.grad.abs().mean().item())
    return sum(grads) / len(grads) if grads else 0.0


# ======== Chargement SRF et PSF ========
def load_R_and_P(path_PR):
    R = sio.loadmat(path_PR)['R'].astype(np.float32)  # (B_m, B_h)
    P = sio.loadmat(path_PR)['P'].astype(np.float32)  # (N_m, N_h)
    return torch.tensor(R, dtype=torch.float32), torch.tensor(P.todense(), dtype=torch.float32)


def train(model, dataloader1, R, P, device, optimizer):
    model.train()

    total_loss_Z = 0.0
    total_loss_XY = 0.0
    total_loss_tot = 0.0
    n_Z = 0
    n_XY = 0

    # 1) Epoch complète DL (L_Z)
    for X, Y, Z in dataloader1:
        X, Y, Z = X.to(device), Y.to(device), Z.to(device)

        optimizer.zero_grad()
        Z_pred = model(X, Y, R, P)
        if Z_pred.shape != Z.shape:
            Z_pred = torch.nn.functional.interpolate(
                Z_pred.unsqueeze(1),
                size=Z.shape[2:],
                mode='bicubic',
                align_corners=False
            ).squeeze(1)

        loss_Z = torch.nn.functional.l1_loss(Z_pred, Z)
        loss_Z.backward()
        optimizer.step()

        total_loss_Z += loss_Z.item()
        n_Z += 1

    avg_loss_Z = total_loss_Z / n_Z if n_Z > 0 else 0.0
    avg_loss_tot = total_loss_tot / max(n_XY, 1)

    return avg_loss_Z, avg_loss_tot


# ======== Fonction de validation ========
def validate(model, dataloader, R, P, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for X, Y, Z in dataloader:
            X, Y, Z = X.to(device), Y.to(device), Z.to(device)
            Z_pred = model(X, Y, R, P)
            if Z_pred.shape != Z.shape:
                Z_pred = torch.nn.functional.interpolate(Z_pred.unsqueeze(1), size=Z.shape[2:], mode='bicubic', align_corners=False).squeeze(1)
            loss = torch.nn.functional.l1_loss(Z_pred, Z)
            total_loss += loss.item()

    return total_loss / len(dataloader)

# ======== Main ========
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--L_msi", type=int, default=1, help="Nombre de L_msi")
    parser.add_argument("--L_hsi", type=int, default=1, help="Nombre de L_hsi")
    parser.add_argument("--L_tot", type=int, default=1, help="Nombre de L_tot")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    # === Dimensions et hyperparamètres ===
    Dataset_name = 'Urban'  
    scale = 8
    n_end = 6
    if Dataset_name == 'PaviaU':
        H_hr = 512
        W_hr = 256
        B_h, B_m = 103, 4
    if Dataset_name == 'Urban':
        H_hr = 304
        W_hr = 304
        B_h, B_m = 162, 12
    H_lr = int(H_hr // scale)
    W_lr = int(W_hr // scale)
    pix_m = H_hr * W_hr
    pix_h = H_lr * W_lr
    n_ep = 100
    batch_size = 8
    blind = True
    toCreate = False
    path_HSI_LR = '/home/SCALMU/Data/Urban_X8/Urban_XYZ.mat'
    data_HSI = sio.loadmat(path_HSI_LR)
    X = data_HSI['X'].astype(np.float32)
    Y = data_HSI['Y'].astype(np.float32)
    print(f"Loaded HSI X shape: {X.shape}, MSI Y shape: {Y.shape}")
    if blind == False:      
        R_np_raw = data_HSI['R'].astype(np.float32)
        P_np_raw = data_HSI['P'].astype(np.float32)
        
        # DENSIFY OBLIGATOIRE
        R_np = np.asarray(R_np_raw.todense() if hasattr(R_np_raw, 'todense') else R_np_raw, dtype=np.float32)
        P_np = np.asarray(P_np_raw.todense() if hasattr(P_np_raw, 'todense') else P_np_raw, dtype=np.float32)
        print("shape of R_np:", R_np.shape, "shape of P_np:", P_np.shape, "dtype of R_np:", R_np.dtype, "dtype of P_np:", P_np.dtype) #float32
        R, P = load_R_and_P(path_HSI_LR)
        R = R.to(device)
        P = P.to(device)
    else:
        H_lr = H_hr // scale
        W_lr = W_hr // scale
        HSI_np = X.astype(np.float32)
        MSI_np = Y.astype(np.float32)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        R_est, ker_P_est, model = blind_net(
            HSI_np, MSI_np,
            max_iter=10000,
            lr=1e-4,
            verb=True,
            device=device,
            dataset_name=Dataset_name,
            ratio = scale
        )
        P_est = build_PSF(
            ker_P=ker_P_est,
            H_h=H_lr,
            W_h=W_lr,
            r=scale,
            device=device,
            dtype=torch.float32
        ) 
        path_save_PR_estimation = f'/home/SCALMU/Model_SCALMU_{args.L_msi}_{args.L_hsi}_{args.L_tot}_L1ZDL_Blind_{blind}_{Dataset_name}/blind_net/'
        os.makedirs(path_save_PR_estimation, exist_ok=True)
        sio.savemat(os.path.join(path_save_PR_estimation, 'PR_estime.mat'), {'R_est': R_est.cpu().numpy(), 'P_est': P_est.cpu().numpy(), 'ker_P_est': ker_P_est.cpu().numpy()})
        R_est = R_est.float()  
        P_est = P_est.float() 
        R_np = R_est.cpu().numpy()
        P_np = P_est.cpu().numpy()
        R = torch.tensor(R_np, dtype=torch.float32).to(device)
        P = torch.tensor(P_np, dtype=torch.float32).to(device)
        print("shape of R_np:", R_np.shape, "shape of P_np:", P_np.shape, "dtype of R_np:", R_np.dtype, "dtype of P_np:", P_np.dtype)
        plot_PR_comparison(gt_dir =path_HSI_LR, est_dir=path_save_PR_estimation)


    pre_path = "/home/SCALMU/"
    train_dir = os.path.join(pre_path, "Train_Blind_1")
    valid_dir = os.path.join(pre_path, "Valid_Blind_1")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(valid_dir, exist_ok=True)    
    model_save_dir = f'/home/SCALMU/Model_SCALMU_{args.L_msi}_{args.L_hsi}_{args.L_tot}_L1ZDL_Blind_{blind}_{Dataset_name}/'
    courb_loss_png_dir = model_save_dir
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(courb_loss_png_dir, exist_ok=True)

    model = SCALMU(B_h, B_m, pix_h, pix_m, n_end,
                       L_init=500,
                       L_msi=args.L_msi,
                       L_hsi=args.L_hsi,
                       L_tot=args.L_tot).to(device)
    #print model's number of parameters
    print(f"======== #params SCALMU: {sum(p.numel() for p in model.parameters())} ========")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    train_lossesZ = []
    train_losses_tot = []
    val_losses = []
    if toCreate == True:
        creat_DL(X, H_hr, W_hr, train_dir, valid_dir,scale=8, num_endmembers=6, num_iter_Train=1000, num_iter_Valid=100)
    else:
        print("Using existing DL datasets.")
    train_DL_dataset = FusionDataset_DL(train_dir, P_np, R_np)
    valid_dataset = FusionDataset_DL(valid_dir, P_np, R_np)
    train_DL_loader = DataLoader(train_DL_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

    for epoch in range(n_ep):
        
        train_loss_Z, train_loss_tot = train(model, train_DL_loader, R, P, device, optimizer)
        val_loss = validate(model, valid_loader, R, P, device)
        train_lossesZ.append(train_loss_Z)
        train_losses_tot.append(train_loss_tot)
        val_losses.append(val_loss)
        print(f"[Epoch {epoch:02d}] Train Loss DL: {train_loss_Z:.6f}| Val Loss: {val_loss:.6f}")

        if epoch % 1 == 0:
            torch.save(model.state_dict(), os.path.join(model_save_dir, f"SCALMU_epoch{epoch}.pth"))

    # === Sauvegarde du graphe des pertes ===
        plt.figure(figsize=(8, 6))
        plt.plot(train_lossesZ, label="Train Loss DL(L1Z)", marker='o')
        plt.plot(val_losses, label="Validation Loss (L1)", marker='s')
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Courbes de perte L1")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(courb_loss_png_dir, "loss.png"))
        plt.close()
        


if __name__ == "__main__":
    main()
