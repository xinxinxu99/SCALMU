
import os
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as fun
import torch.nn.functional as F

class BlurDown(object):
    def __init__(self, ratio):
        self.ratio = ratio

    def __call__(self, input_tensor: torch.Tensor, psf, pad):
        
        blur = F.conv2d(input_tensor, psf, stride=1, padding=pad, groups=1)
        out  = F.interpolate(
            blur, 
            scale_factor=1.0/self.ratio, 
            mode='bicubic', 
            align_corners=False
        )
        return out  




class BlindNet(nn.Module):
    def __init__(self, hs_bands, ms_bands, ker_size, ratio):
        super().__init__()
        self.hs_bands = hs_bands
        self.ms_bands = ms_bands
        self.ker_size = ker_size
        self.ratio = ratio
        self.pad_num = int((self.ker_size -1) / 2)

      
        psf = torch.ones([1, 1, self.ker_size, self.ker_size]) * (1.0 / (self.ker_size ** 2))
        print("init PSF shape:", psf.shape)
        self.psf = nn.Parameter(psf)

    
        srf = torch.ones([self.ms_bands, self.hs_bands, 1, 1]) * (1.0 / self.hs_bands)
        self.srf = nn.Parameter(srf)

       
        self.blur_down = BlurDown(self.ratio)

    def forward(self, Y, Z):

        srf_div = torch.sum(self.srf, dim=1, keepdim=True)
        srf_div = torch.div(1.0, srf_div)
        srf_div = torch.transpose(srf_div, 0, 1)  
        Y_resh = Y.permute(1, 0, 2, 3)  # (1,B_h,H_h,W_h)
 
        Ylow = fun.conv2d(Y_resh, self.srf, bias=None) 
        Ylow = Ylow.unsqueeze(1)                        
        Ylow = torch.mul(Ylow, srf_div)
        Ylow = torch.clamp(Ylow, 0.0, 1.0) 
        Ylow = Ylow.squeeze(0)
        Ylow = Ylow.permute(1, 0, 2, 3)
        Zlow = self.blur_down(Z, self.psf, self.pad_num)
        Zlow = torch.clamp(Zlow, 0.0, 1.0)
        return Ylow, Zlow


def check_weight(model):
    if hasattr(model, 'psf'):
        w = model.psf.data
        w.clamp_(0.0, None)#1.0)
        psf_div = torch.sum(w)
        psf_div = torch.div(1.0, psf_div)
        w.mul_(psf_div)

    if hasattr(model, 'srf'):
        w = model.srf.data
        w.clamp_(0.0, None)#10.0)
        srf_div = torch.sum(w, dim=1, keepdim=True)
        srf_div = torch.div(1.0, srf_div)
        w.mul_(srf_div)


def blind_net(HSI_np, MSI_np, max_iter=1000, lr=5e-4, verb=True, device='cuda', dataset_name="Urban", ratio=8):

    HSI_np = HSI_np.astype(np.float32)
    MSI_np = MSI_np.astype(np.float32)
    B_h, N_h = HSI_np.shape
    B_m, N_m = MSI_np.shape
    if dataset_name == 'PaviaU':
        print("PaviaU dataset selected")
        H_m = 512
        W_m = 256
        H_h = int(H_m // ratio)
        W_h = int(W_m // ratio)

    elif dataset_name == 'Urban':
        print("Urban dataset selected")
        H_m = 304
        W_m = 304
        H_h = int(H_m // ratio)
        W_h = int(W_m // ratio)
    else:
        print("Default dataset selected, assuming square images")
        H_m = W_m = int(np.sqrt(N_m))
        H_h = W_h = int(np.sqrt(N_h))
    
    HSI_img = HSI_np.reshape(B_h, H_h, W_h)
    MSI_img = MSI_np.reshape(B_m, H_m, W_m)

    HSI_t = torch.from_numpy(HSI_img).unsqueeze(1).to(device)  
    MSI_t = torch.from_numpy(MSI_img).unsqueeze(1).to(device)  
    ker_size =2 * ratio - 1

    model = BlindNet(hs_bands=B_h, ms_bands=B_m, ker_size=ker_size, ratio=ratio).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(max_iter):
        Ylow, Zlow = model(HSI_t, MSI_t)
        #print("shape YZlow", Ylow.shape, Zlow.shape)
        if Ylow.shape[2:] != Zlow.shape[2:]:
            Zlow = fun.interpolate(Zlow, size=Ylow.shape[2:], mode='bilinear', align_corners=False)

        loss = torch.norm(Ylow - Zlow, p='fro')

        if verb and (epoch + 1) % 100 == 0:
            print(f"=========epoch: {epoch+1}, lr: {lr}, loss: {loss.item():.6f}=========", end='\r')
        model.apply(check_weight)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    psf = model.psf.detach().cpu().numpy().squeeze()   
    srf = model.srf.detach().cpu().numpy().squeeze()  

    P_est = torch.from_numpy(psf)   
    R_est = torch.from_numpy(srf)   

    return R_est, P_est, model


def build_PSF(
    ker_P: torch.Tensor,
    H_h: int,
    W_h: int,
    r: int,
    device=None,
    dtype=None,
) -> torch.Tensor:
 

    if device is None:
        device = ker_P.device
    if dtype is None:
        dtype = ker_P.dtype

    ker_P = ker_P.to(device=device, dtype=dtype)
    ker_P = ker_P / ker_P.sum()  #

    H_m = H_h * r
    W_m = W_h * r
    N_h = H_h * W_h
    N_m = H_m * W_m
    P = torch.zeros(N_h, N_m, device=device, dtype=dtype)
    kH, kW = ker_P.shape
    ker_4d = ker_P.view(1, 1, kH, kW)
    for idx_hr in range(N_h):
        imp_hr = torch.zeros(1, 1, H_m, W_m, device=device, dtype=dtype)
        y_hr = idx_hr // W_h
        x_hr = idx_hr % W_h

        y_m = y_hr * r + r // 2
        x_m = x_hr * r + r // 2
        if 0 <= y_m < H_m and 0 <= x_m < W_m:
            imp_hr[0, 0, y_m, x_m] = 1.0

        blur_hr = F.conv2d(
            imp_hr,
            ker_4d,
            padding=(kH // 2, kW // 2)
        ) 
        blur_lr = F.interpolate(
            blur_hr,
            size=(H_h, W_h),
            mode='bicubic',
            align_corners=False,
        )  
        col = blur_lr.view(-1)  

        P[idx_hr, :] = 0.0  
        P[idx_hr, :] = col.repeat_interleave(r * r)[:N_m]

    P = P / (P.sum(dim=1, keepdim=True) + 1e-8)

    return P
