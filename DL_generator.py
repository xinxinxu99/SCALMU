import numpy as np
from scipy import io as sio
import random
from scipy.io import savemat
from scipy.ndimage import gaussian_filter, zoom
import os

def in_leaf_numba(X0, Y0, Lx, Ly, angle_deg, X, Y):
    angle_rad = np.deg2rad(angle_deg)
    cond1 = ((X-X0)*np.cos(angle_rad) + (Y-Y0)*np.sin(angle_rad)) < Lx/2
    cond2 = ((X-X0)*np.cos(angle_rad) + (Y-Y0)*np.sin(angle_rad)) > -Lx/2
    cond3 = ((Y-Y0)*np.cos(angle_rad) - (X-X0)*np.sin(angle_rad)) < Ly/2
    cond4 = ((Y-Y0)*np.cos(angle_rad) - (X-X0)*np.sin(angle_rad)) > -Ly/2
    return cond1 & cond2 & cond3 & cond4

def pick_abund_value(Abund):
    x_rand = random.randint(0, Abund.shape[0] - 1)
    y_rand = random.randint(0, Abund.shape[1] - 1)
    return Abund[:, x_rand, y_rand]

def creat_abund(height, weight, num_endmembers, Xmin, Xmax, Ymin, Ymax, A):
    abund = np.zeros((num_endmembers, height, weight), dtype=np.float32)
    #print("A shape in creat_abund:", A.shape)
    mapping2D = np.ones((height, weight), dtype=np.uint8)
    X, Y = np.meshgrid(np.arange(height), np.arange(weight), indexing='ij')

    while np.sum(mapping2D) > 0:
        X0 = np.random.randint(0, height)
        Y0 = np.random.randint(0, weight)
        Lx = np.random.randint(Xmin, Xmax)
        Ly = np.random.randint(Ymin, Ymax)
        angle_deg = np.random.randint(45, 90)
        random_abund_val = A[:, np.random.randint(0, A.shape[1]), np.random.randint(0, A.shape[2])]

        mask = (mapping2D == 1) & in_leaf_numba(X0, Y0, Lx, Ly, angle_deg, X, Y)
        for endmember in range(num_endmembers):
            abund[endmember, mask] = random_abund_val[endmember]
        mapping2D[mask] = 0

    return abund.astype(np.float32) 

def mu_unmixing(X, n_end, L_MU):
    """
    X: (bands, pixels)
    Renvoie A: (n_end, pixels) et S: (bands, n_end)
    """
    bands, pixels = X.shape
    A = np.random.rand(n_end, pixels).astype(np.float32) + 1e-6
    S = np.random.rand(bands, n_end).astype(np.float32) + 1e-6 
    for iter in range(L_MU):
        XAT = X @ A.T
        denom_S = S @ (A @ A.T) + 1e-6
        S *= XAT / denom_S
        S = np.clip(S, 1e-8, None)
        STX = S.T @ X
        denom_A = (S.T @ S) @ A + 1e-6
        A *= STX / denom_A
        A = np.clip(A, 1e-8, 1.0)
    return A.astype(np.float32), S.astype(np.float32)

def creat_DL(X, H_hr, W_hr, train_dir, valid_dir,scale=8, num_endmembers=6, num_iter_Train=100, num_iter_Valid=10):

    height = 2 * H_hr
    weight = 2 * W_hr
    H_lr = int(H_hr // scale)
    W_lr = int(W_hr // scale)
    Xmin = 2 * 2 * scale
    Xmax = 2 * 30 * scale
    Ymin = 2 * 2 * scale
    Ymax = 2 * 30 * scale
    sig = (0, 2, 2)
    L_MU = 500
    for k in range(num_iter_Train):
        A, S_h = mu_unmixing(X, num_endmembers, L_MU)
        A_img = A.reshape((num_endmembers, H_lr, W_lr))
        abund = creat_abund(height, weight, num_endmembers,Xmin, Xmax, Ymin, Ymax, A_img)
        abundHR = gaussian_filter(abund, sigma=sig)
        abundHR = zoom(abundHR, (1, 0.5, 0.5), order=1)
        A_DL_m = abundHR.reshape((num_endmembers, -1))
        DL_SR = S_h @ A_DL_m  # SRI DL
        save_path = os.path.join(train_dir, f"DL_Fusion_{num_endmembers}_{k+1}.mat")
        print(f"========Creating Train set : {k+1}/{num_iter_Train}========", end='\r')
        savemat(save_path, {'Z': DL_SR.astype(np.float32)})
    for kk in range(num_iter_Valid):
        A, S_h = mu_unmixing(X, num_endmembers, L_MU)
        A_img = A.reshape((num_endmembers, H_lr, W_lr))
        abund = creat_abund(height, weight, num_endmembers, Xmin, Xmax, Ymin, Ymax, A_img)
        abundHR = gaussian_filter(abund, sigma=sig)
        abundHR = zoom(abundHR, (1, 0.5, 0.5), order=1)
        A_DL_m = abundHR.reshape((num_endmembers, -1))
        DL_SR = S_h @ A_DL_m  # SRI DL
        save_path = os.path.join(valid_dir, f"DL_Fusion_{num_endmembers}_{kk+1}.mat")
        print(f"========Creating Valid set : {kk+1}/{num_iter_Valid}========", end='\r')
        savemat(save_path, {'Z': DL_SR.astype(np.float32)})
