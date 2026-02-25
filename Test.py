import os
import torch
import numpy as np
import scipy.io as sio
import math
from Model_SCALMU_0_only import SCALMU

def PSNR(pred, gt):
    valid = gt - pred
    rmse = np.sqrt(np.mean(valid ** 2))
    if rmse == 0:
        return 100
    return 20 * math.log10(1.0 / rmse)

def SAM(pred, gt):
    eps = 2.2204e-16
    pred = np.where(pred == 0, eps, pred)
    gt = np.where(gt == 0, eps, gt)
    nom = np.sum(pred * gt, axis=0)
    denom1 = np.sqrt(np.sum(pred ** 2, axis=0))
    denom2 = np.sqrt(np.sum(gt ** 2, axis=0))
    sam = np.arccos(np.clip(nom / (denom1 * denom2 + eps), -1.0, 1.0))
    sam = np.nan_to_num(sam)
    return np.mean(sam) * 180 / np.pi

def ERGAS(reference, estimate, r=8):
    B = reference.shape[0]
    mse = np.mean((reference - estimate) ** 2, axis=1)
    mean = np.mean(reference, axis=1)
    return 100 / r * np.sqrt(np.sum(mse / (mean ** 2 + 1e-8)) / B)

def load_R_and_P(path_srf):
    R = sio.loadmat(path_srf)['R']
    P = sio.loadmat(path_srf)['P']
    return torch.tensor(R, dtype=torch.float32), torch.tensor(P.todense(), dtype=torch.float32)

def test(model_path, test_mat_path, srf_path, output_path, B_h=162, B_m=12, n_end=6, scale=8, L_msi=1, L_hsi=1, L_tot=1, save_result=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = sio.loadmat(test_mat_path)
    X = torch.tensor(data['X'], dtype=torch.float32).to(device)
    Y = torch.tensor(data['Y'], dtype=torch.float32).to(device)
    Z_gt = torch.tensor(data['Z'], dtype=torch.float32).to(device)
    Z = Z_gt.clone().to(device)
    B_h, N_h = X.shape
    B_m, N_m = Y.shape
    R, P = load_R_and_P(srf_path)
    R = R.to(device)
    P = P.to(device)
    model = SCALMU(B_h, B_m, N_h, N_m, n_end, L_init=500, L_msi=L_msi, L_hsi=L_hsi, L_tot=L_tot).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    with torch.no_grad():
        X = X.unsqueeze(0)
        Y = Y.unsqueeze(0)
        Z_pred = model(X, Y, R, P)
        Z_pred = Z_pred.squeeze(0)
        if Z_pred.shape != Z.shape:
            Z_pred = torch.nn.functional.interpolate(Z_pred.unsqueeze(1), size=Z.shape[2:], mode='bicubic', align_corners=False).squeeze(1)
    Z_pred_np = Z_pred.cpu().numpy()
    Z_gt_np = Z_gt.cpu().numpy()
    psnr = PSNR(Z_pred_np, Z_gt_np)
    sam = SAM(Z_pred_np, Z_gt_np)
    ergas_val = ERGAS(Z_gt_np, Z_pred_np, r=scale)
    print(f"PSNR:  {psnr:.4f} dB, SAM:  {sam:.4f} deg, ERGAS: {ergas_val:.4f}")
    if save_result:
        sio.savemat(output_path, {
            'Z_pred': Z_pred_np,   
        })
    return psnr, sam, ergas_val, Z_pred_np
pre_path = "/home/ids/SCALMU/Model_SCALMU_6_6_6_L1ZDL_Blind_True_Urban/"
result_file = f"{pre_path}Resultat_test.txt"

def append_result(A, B, C, PSNR, SAM, ERGAS, best_epoch):
    line = f"L_msi={A} & L_hsi={A}, L_tot={B} : PSNR={PSNR:.4f}, SAM={SAM:.4f}, ERGAS={ERGAS:.4f}, best_epoch={best_epoch}\n"
    with open(result_file, "a") as f:
        f.write(line)

if __name__ == "__main__":
    test_mat_path ="/home/Data/Urban_X8/Urban_XYZ.mat" 
    srf_path = test_mat_path
    open(result_file, "w").close()
    best_psnr_val = -1
    best_sam_val = -1
    best_ergas_val = -1
    best_epoch = -1
    best_Z_pred_np = None
    A, B, C = 6, 6, 6
    for epoch_num in range(1, 100):
        print(f"Testing config A={A}, B={B}, C={C}, epoch={epoch_num}")
        model_path = f"{pre_path}SCALMU_epoch{epoch_num}.pth"
        output_path = f"{pre_path}SR_Result_SCALMU_epoch{epoch_num}_on_DL.mat"
        if not os.path.exists(model_path):
            print(f"Le fichier {model_path} n'existe pas, skipping...")
            continue
        psnr, sam, ergas_val, Z_pred_np = test(
            model_path=model_path,
            test_mat_path=test_mat_path,
            srf_path=srf_path,
            output_path=output_path,
            save_result=False,
            L_msi=A,
            L_hsi=B,
            L_tot=C)
        if psnr > best_psnr_val:
            best_psnr_val = psnr
            best_sam_val = sam
            best_ergas_val = ergas_val
            best_epoch = epoch_num
            best_Z_pred_np = Z_pred_np
  
    if best_epoch != -1:
        print(f"Best epoch #{best_epoch}: PSNR={best_psnr_val:.4f}, SAM={best_sam_val:.4f}, ERGAS={best_ergas_val:.4f}")
        # Sauvegarde directe du meilleur en mémoire (sans retest)
        best_output_path = f"{pre_path}SR_Result_SCALMU_best_epoch{best_epoch}_on_DL.mat"
        sio.savemat(best_output_path, {'Z_pred': best_Z_pred_np})
        print(f"Best result saved: {best_output_path}")
        append_result(A, B, C, best_psnr_val, best_sam_val, best_ergas_val, best_epoch)
    else:
        print(f"No file found A={A}, B={B}, C={C}")
