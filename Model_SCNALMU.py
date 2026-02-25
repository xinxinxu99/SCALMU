import torch
import torch.nn as nn

class EndmemberMLP(nn.Module):
    def __init__(self, B, R):
        super().__init__()
        self.B, self.R = B, R
        self.net = nn.Sequential(
            nn.Linear(B * R, 130),
            nn.ReLU(),
            nn.Linear(130, 75),
            nn.ReLU(),
            nn.Linear(75, B * R),
            nn.Softplus()
        )

    def forward(self, S):
        # S: (BATCH, B, R)
        BATCH = S.shape[0]
        x = S.view(BATCH, -1)   
        out = self.net(x)
        return out.view(BATCH, self.B, self.R)


class AbundanceCNN(nn.Module):
    def __init__(self, R, N, H=None, W=None):
        super().__init__()
        self.R, self.N = R, N
        if H is None or W is None:
            assert int(N ** 0.5) ** 2 == N, "Provide H and W or ensure N is a square"
            H = W = int(N ** 0.5)
        self.H, self.W = H, W
        self.net = nn.Sequential(
            nn.Conv2d(R, 32, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 16, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 8, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(8, R, 5, padding=2),
            nn.Softplus()
        )

    def forward(self, A):
        BATCH = A.shape[0]
        A_2D = A.view(BATCH, self.R, self.H, self.W)
        out = self.net(A_2D)
        return out.view(BATCH, self.R, self.N)


class RALMU(nn.Module):
    def __init__(self, B, R, N, L):
        super().__init__()
        self.B, self.R, self.N = B, R, N
        self.L = L

        if N == 610*340:
            self.H, self.W = 610, 340
        elif N == int(610//8)*int(340//8):
            self.H, self.W = int(610//8), int(340//8)
        elif N == 512*256:
            self.H, self.W = 512, 256
        elif N == int(512//8)*int(256//8):
            self.H, self.W = int(512//8), int(256//8)  
        else:
            self.H = self.W = int(N ** 0.5)

        #self.W_S = nn.ModuleList([EndmemberMLP(B, R) for _ in range(L)])
        #self.W_A = nn.ModuleList([AbundanceCNN(R, N, self.H, self.W) for _ in range(L)])
        self.W_S = nn.ParameterList([nn.Parameter(torch.ones(B, R)) for _ in range(L)])
        self.W_A = nn.ParameterList([nn.Parameter(torch.ones(R, N)) for _ in range(L)])


    def forward(self, X, S_init, A_init, L):
        BATCH = S_init.shape[0] 
        S = S_init.clone()
        A = A_init.clone()

        for l in range(self.L):
            # Update S
            num_S = torch.bmm(X, A.transpose(1, 2))                   # (BATCH, B, R)
            denom_S = torch.bmm(torch.bmm(S, A), A.transpose(1, 2)) 
            #W_S = self.W_S[l](S)
            W_S = self.W_S[l].expand(BATCH, -1, -1)

            S = S * W_S * (num_S / denom_S)
            S = torch.clamp(S, min=1e-6)

            # Update A
            num_A = torch.bmm(S.transpose(1, 2), X)                   # (BATCH, R, N)
            denom_A = torch.bmm(torch.bmm(S.transpose(1, 2), S), A) 
            #W_A = self.W_A[l](A)
            W_A = self.W_A[l].expand(BATCH, -1, -1)

            A = A * W_A * (num_A / denom_A)
            A = torch.clamp(A, min=1e-6, max=1.0)
        return S, A, W_A, W_S


class SCALMU(nn.Module):
    def __init__(self, B_h, B_m, pix_h, pix_m, n_end, L_init=500, L_msi=10, L_hsi=10, L_tot=2):
        super().__init__()
        self.n_end = n_end
        self.L_init = L_init
        self.L_msi = L_msi
        self.L_hsi = L_hsi
        self.L_tot = L_tot

        self.S_h = nn.Parameter(torch.rand(1, B_h, n_end))       # broadcast sur batch
        self.A_m = nn.Parameter(torch.rand(1, n_end, pix_m))     # idem

        self.hsi_step = RALMU(B_h, n_end, pix_h, L_hsi)
        self.msi_step = RALMU(B_m, n_end, pix_m, L_msi)

    def forward(self, X, Y, R, P):
        """
        X: (BATCH, B_h, pix_h)
        Y: (BATCH, B_m, pix_m)
        R: (B_m, B_h)
        P: (pix_m, pix_h)
        """
        BATCH = X.shape[0]
        device = X.device
        A_h = torch.rand((BATCH, self.n_end, X.shape[2]), device=device).clamp(min=1e-6, max=1.0)
        S_h = self.S_h.expand(BATCH, -1, -1).clone()
        for _ in range(self.L_init):
            num_S = torch.bmm(X, A_h.transpose(1, 2))
            denom_S = torch.bmm(torch.bmm(S_h, A_h), A_h.transpose(1, 2)) + 1e-8
            S_h = S_h * (num_S / denom_S).clamp(min=1e-6)
            S_h = torch.clamp(S_h, min=1e-6)

            num_A = torch.bmm(S_h.transpose(1, 2), X)
            denom_A = torch.bmm(torch.bmm(S_h.transpose(1, 2), S_h), A_h) + 1e-8
            A_h = A_h * (num_A / denom_A).clamp(min=1e-6)
            A_h = torch.clamp(A_h, min=1e-6, max=1.0)
        S_m = torch.bmm(R.expand(BATCH, -1, -1), S_h)  # (BATCH, B_m, R)
        A_m = self.A_m.expand(BATCH, -1, -1).clone()
        for _ in range(self.L_tot):
            S_m, A_m, W_A_m, W_S_m = self.msi_step(Y, S_m, A_m, self.L_msi)
            A_h = torch.bmm(A_m, P.T.expand(BATCH, -1, -1))
            A_h = torch.clamp(A_h, min=1e-6, max=1.0)
            S_h, A_h, W_A_h, W_S_h = self.hsi_step(X, S_h, A_h, self.L_hsi)
            S_m = torch.bmm(R.expand(BATCH, -1, -1), S_h)

        Z = torch.bmm(S_h, A_m)
        return Z 