import time
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F


def sym_pit_steps(z: torch.Tensor) -> torch.Tensor:
    """Symmetric pit-and-plateau activation around zero with leaky gradient slope."""
    az = z.abs()
    s_in = torch.sigmoid(3.0 * (az - 0.8))
    s_out = torch.sigmoid(3.0 * (az - 2.0))
    return (s_in + s_out) - 1.0 + 0.05 * z


def build_10_datasets(seed: int = 42, device: torch.device = torch.device('cpu')):
    """Builds 10 diverse benchmark tasks with consistent train/test standardization."""
    rng = np.random.RandomState(seed)
    datasets = {}

    def pack(X_tr, X_te, y_tr, y_te, n_cls):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr).astype(np.float32)
        X_te = sc.transform(X_te).astype(np.float32)
        return (
            torch.tensor(X_tr, device=device),
            torch.tensor(y_tr, dtype=torch.long, device=device),
            torch.tensor(X_te, device=device),
            torch.tensor(y_te, dtype=torch.long, device=device),
            X_tr.shape[1],
            n_cls,
        )

    # 1. Double Spiral
    n_half = 300
    th = np.sqrt(rng.rand(n_half)) * 2.8 * np.pi
    X1 = np.vstack([
        np.c_[np.cos(th) * (2 * th + np.pi), np.sin(th) * (2 * th + np.pi)] + rng.randn(n_half, 2) * 0.35,
        np.c_[np.cos(th) * (-2 * th - np.pi), np.sin(th) * (-2 * th - np.pi)] + rng.randn(n_half, 2) * 0.35,
    ])
    y1 = np.hstack([np.zeros(n_half), np.ones(n_half)])
    datasets['01. Double Spiral'] = pack(*train_test_split(X1, y1, test_size=0.25, stratify=y1, random_state=seed), 2)

    # 2. Trap Moons (+25% Label Noise)
    X2, y2 = make_moons(n_samples=600, noise=0.28, random_state=seed)
    X2_tr, X2_te, y2_tr, y2_te = train_test_split(X2, y2, test_size=0.25, stratify=y2, random_state=seed)
    flip = rng.rand(len(y2_tr)) < 0.25
    y2_tr[flip] = 1 - y2_tr[flip]
    datasets['02. Trap Moons (+25%)'] = pack(X2_tr, X2_te, y2_tr, y2_te, 2)

    # 3. Breast Cancer
    X3, y3 = load_breast_cancer(return_X_y=True)
    datasets['03. Breast Cancer'] = pack(*train_test_split(X3, y3, test_size=0.25, stratify=y3, random_state=seed), 2)

    # 4. Wine Chemistry
    X4, y4 = load_wine(return_X_y=True)
    datasets['04. Wine (3-Class)'] = pack(*train_test_split(X4, y4, test_size=0.25, stratify=y4, random_state=seed), 3)

    # 5. Digits 8x8
    X5, y5 = load_digits(return_X_y=True)
    datasets['05. Digits 8x8'] = pack(*train_test_split(X5, y5, test_size=0.25, stratify=y5, random_state=seed), 10)

    # 6. Chaotic Time-Series Forecasting (+5 Steps Ahead)
    total_steps = 900
    s = np.zeros(total_steps)
    s[0] = 0.2 + 0.05 * rng.rand()
    for t in range(1, total_steps):
        s[t] = 3.92 * s[t - 1] * (1.0 - s[t - 1]) + 0.02 * np.sin(0.15 * t)
    win = 12
    X6 = np.array([s[i : i + win] for i in range(total_steps - win - 5)])
    y6 = np.digitize(s[win + 5 :] - s[win : total_steps - 5], bins=[-0.15, 0.15])
    split6 = int(0.75 * len(X6))
    datasets['06. Future Chaos (+5)'] = pack(X6[:split6], X6[split6:], y6[:split6], y6[split6:], 3)

    # 7. Multi-Step Parity XOR Logic
    X7 = rng.randint(0, 2, size=(800, 10)).astype(np.float32)
    y7 = ((X7[:, :5].sum(axis=1).astype(np.int64) % 2) ^ (X7[:, 5:].sum(axis=1).astype(np.int64) % 2))
    datasets['07. Parity Logic'] = pack(*train_test_split(X7, y7, test_size=0.25, stratify=y7, random_state=seed), 2)

    # 8. OOD Scale Generalization (Train [-1, 1] -> Test [-2.5, 2.5])
    X8_tr = rng.uniform(-1.0, 1.0, size=(500, 8)).astype(np.float32)
    y8_tr = ((X8_tr[:, 0] * X8_tr[:, 1] + X8_tr[:, 2] - X8_tr[:, 3]) > 0).astype(np.int64)
    X8_te = rng.uniform(-2.5, 2.5, size=(200, 8)).astype(np.float32)
    y8_te = ((X8_te[:, 0] * X8_te[:, 1] + X8_te[:, 2] - X8_te[:, 3]) > 0).astype(np.int64)
    datasets['08. OOD Scale (x2.5)'] = (
        torch.tensor(X8_tr, device=device), torch.tensor(y8_tr, dtype=torch.long, device=device),
        torch.tensor(X8_te, device=device), torch.tensor(y8_te, dtype=torch.long, device=device), 8, 2
    )

    # 9. Sensor Damage Fault Tolerance (30% Input Dropout at Test Time)
    X9_tr, X9_te, y9_tr, y9_te = train_test_split(X5, y5, test_size=0.25, stratify=y5, random_state=seed)
    sc9 = StandardScaler()
    X9_tr = sc9.fit_transform(X9_tr).astype(np.float32)
    X9_te = sc9.transform(X9_te).astype(np.float32)
    X9_te[rng.rand(*X9_te.shape) < 0.30] = 0.0
    datasets['09. 30% Sensor Fault'] = (
        torch.tensor(X9_tr, device=device), torch.tensor(y9_tr, dtype=torch.long, device=device),
        torch.tensor(X9_te, device=device), torch.tensor(y9_te, dtype=torch.long, device=device), 64, 10
    )

    # 10. Catastrophic Forgetting (Split-Digits 0..4 -> 5..9 Without Replay)
    datasets['10. Forgetting (Split)'] = pack(*train_test_split(X5, y5, test_size=0.25, stratify=y5, random_state=seed), 10)
    return datasets


# ==============================================================================
# 1. Coordinate Hyper-Network with Directional Geometric Shifts
# ==============================================================================
class GeoShiftHyperNet(nn.Module):
    """Generates input-conditioned weight matrices with row, column, and diagonal shifts."""
    def __init__(self, in_dim: int, out_dim: int, hid: int = 28, active_shifts: tuple = ('col',)):
        super().__init__()
        self.hid = hid
        self.active_shifts = list(active_shifts)
        self.in_proj = nn.Linear(in_dim, hid)
        self.head = nn.Linear(hid, out_dim)

        coords = torch.linspace(-1.0, 1.0, hid)
        rr, cc = torch.meshgrid(coords, coords, indexing='ij')
        self.register_buffer('rr', rr)
        self.register_buffer('cc', cc)
        self.register_buffer('d1', rr - cc)
        self.register_buffer('d2', rr + cc)

        self.base_builder = nn.Sequential(nn.Linear(in_dim, 24), nn.GELU(), nn.Linear(24, 4))
        self.shifters = nn.ModuleDict({
            'row': nn.Sequential(nn.Linear(in_dim, 16), nn.GELU(), nn.Linear(16, hid)),
            'col': nn.Sequential(nn.Linear(in_dim, 16), nn.GELU(), nn.Linear(16, hid)),
            'diag1': nn.Sequential(nn.Linear(in_dim, 16), nn.GELU(), nn.Linear(16, 2)),
            'diag2': nn.Sequential(nn.Linear(in_dim, 16), nn.GELU(), nn.Linear(16, 2)),
        })

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        c_base = self.base_builder(x)
        W = (
            c_base[:, 0].view(B, 1, 1)
            + c_base[:, 1].view(B, 1, 1) * self.rr.unsqueeze(0)
            + c_base[:, 2].view(B, 1, 1) * self.cc.unsqueeze(0)
            + c_base[:, 3].view(B, 1, 1) * (self.rr * self.cc).unsqueeze(0)
        )

        if 'row' in self.active_shifts:
            W = W + 0.4 * self.shifters['row'](x).unsqueeze(2)
        if 'col' in self.active_shifts:
            W = W + 0.4 * self.shifters['col'](x).unsqueeze(1)
        if 'diag1' in self.active_shifts:
            cd1 = self.shifters['diag1'](x)
            W = W + 0.4 * (cd1[:, 0].view(B, 1, 1) * self.d1.unsqueeze(0) + cd1[:, 1].view(B, 1, 1) * self.d1.pow(2).unsqueeze(0))
        if 'diag2' in self.active_shifts:
            cd2 = self.shifters['diag2'](x)
            W = W + 0.4 * (cd2[:, 0].view(B, 1, 1) * self.d2.unsqueeze(0) + cd2[:, 1].view(B, 1, 1) * self.d2.pow(2).unsqueeze(0))

        h = F.gelu(self.in_proj(x)).unsqueeze(1)
        h_out = F.gelu(torch.bmm(h, W / np.sqrt(self.hid)).squeeze(1))
        return self.head(h_out)


# ==============================================================================
# 2. Col-Shift MLP Block & Cross-Spliced Mega-Hybrid (Splice 3-MLP + Col-Shift + PitSteps)
# ==============================================================================
class ColShiftMLPBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, w: int = 64, use_col_shift: bool = False, use_pit_steps: bool = False):
        super().__init__()
        self.use_col_shift = use_col_shift
        self.act = sym_pit_steps if use_pit_steps else F.gelu

        self.l1 = nn.Linear(in_dim, w)
        self.l2 = nn.Linear(w, w)
        self.head = nn.Linear(w, out_dim)

        if use_col_shift:
            self.col_shifter = nn.Sequential(nn.Linear(in_dim, 16), nn.GELU(), nn.Linear(16, w))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.act(self.l1(x))
        z2 = self.l2(h1)
        if self.use_col_shift:
            col_shift = self.col_shifter(x)
            z2 = z2 + 0.35 * h1.sum(dim=-1, keepdim=True) * col_shift / np.sqrt(h1.size(-1))
        h2 = self.act(z2)
        return self.head(h2)


class MegaHybridSplice3Net(nn.Module):
    """Combines 3-way horizontal/diagonal weight splicing, dynamic column shifts, and Symmetric Pit-Steps."""
    def __init__(self, in_dim: int, out_dim: int, w: int = 36, use_col_shift: bool = True, use_pit_steps: bool = True):
        super().__init__()
        self.w = w
        self.nets = nn.ModuleList([
            ColShiftMLPBlock(in_dim, out_dim, w=w, use_col_shift=use_col_shift, use_pit_steps=use_pit_steps)
            for _ in range(3)
        ])

    @torch.no_grad()
    def splice_step(self, step_idx: int):
        t = self.w // 3
        m0, m1, m2 = self.nets[0], self.nets[1], self.nets[2]
        if step_idx % 2 == 0:
            c0 = m0.l2.weight[:t].clone()
            m0.l2.weight[:t].copy_(m1.l2.weight[:t])
            m1.l2.weight[:t].copy_(m2.l2.weight[:t])
            m2.l2.weight[:t].copy_(c0)
        else:
            d0 = m0.l2.weight[t : 2 * t, t : 2 * t].clone()
            m0.l2.weight[t : 2 * t, t : 2 * t].copy_(m1.l2.weight[t : 2 * t, t : 2 * t])
            m1.l2.weight[t : 2 * t, t : 2 * t].copy_(m2.l2.weight[t : 2 * t, t : 2 * t])
            m2.l2.weight[t : 2 * t, t : 2 * t].copy_(d0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum(net(x) for net in self.nets) / 3.0


def run_benchmark(seeds: tuple[int, ...] = (42, 100, 777)):
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [
        ('0. Standard MLP (GELU)', lambda i, o: ColShiftMLPBlock(i, o, w=68, use_col_shift=False, use_pit_steps=False), False),
        ('1. MLP + Col-Shift (GELU)', lambda i, o: ColShiftMLPBlock(i, o, w=64, use_col_shift=True, use_pit_steps=False), False),
        ('2. MLP + Col-Shift + PitSteps', lambda i, o: ColShiftMLPBlock(i, o, w=64, use_col_shift=True, use_pit_steps=True), False),
        ('3. Splice 3-MLP (GELU)', lambda i, o: MegaHybridSplice3Net(i, o, w=39, use_col_shift=False, use_pit_steps=False), True),
        ('4. MEGA-HYBRID (All 3 Combined)', lambda i, o: MegaHybridSplice3Net(i, o, w=36, use_col_shift=True, use_pit_steps=True), True),
    ]

    ds_names = list(build_10_datasets(42, device).keys())
    scores = {ds: {m[0]: [] for m in models} for ds in ds_names}

    for sd in seeds:
        ds_pack = build_10_datasets(sd, device)
        for ds_name, (X_tr, y_tr, X_te, y_te, in_dim, out_dim) in ds_pack.items():
            is_forgetting = ds_name.startswith('10.')
            for m_name, fn, is_splice in models:
                torch.manual_seed(sd)
                net = fn(in_dim, out_dim).to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=0.009, weight_decay=1e-3)

                if not is_forgetting:
                    best = 0.0
                    for ep in range(75):
                        net.train()
                        opt.zero_grad()
                        F.cross_entropy(net(X_tr), y_tr).backward()
                        opt.step()
                        if is_splice and ep in (15, 30, 45, 60):
                            net.splice_step(ep // 15)
                        net.eval()
                        with torch.no_grad():
                            best = max(best, (net(X_te).argmax(1) == y_te).float().mean().item() * 100.0)
                    scores[ds_name][m_name].append(best)
                else:
                    m1, m2 = y_tr < 5, y_tr >= 5
                    for _ in range(40):
                        net.train()
                        opt.zero_grad()
                        F.cross_entropy(net(X_tr[m1]), y_tr[m1]).backward()
                        opt.step()
                    for ep in range(40):
                        net.train()
                        opt.zero_grad()
                        F.cross_entropy(net(X_tr[m2]), y_tr[m2]).backward()
                        opt.step()
                        if is_splice and ep in (10, 20, 30):
                            net.splice_step(ep // 10)
                    net.eval()
                    with torch.no_grad():
                        scores[ds_name][m_name].append((net(X_te).argmax(1) == y_te).float().mean().item() * 100.0)

    print('=' * 124)
    print(f'ABLATION & MEGA-HYBRID BENCHMARK (10 DATASETS x 3 SEEDS) | Total Time: {time.time()-t0:.1f}s')
    print('=' * 124)
    totals = {m[0]: [] for m in models}
    for ds_name in ds_names:
        means = {m[0]: np.mean(scores[ds_name][m[0]]) for m in models}
        for k, v in means.items():
            totals[k].append(v)
        print(f"{ds_name:<24} | " + " | ".join([f"{means[m[0]]:15.2f}%" for m in models]))
    print('-' * 124)
    print(f"{'OVERALL MEAN (10 DS)':<24} | " + " | ".join([f"{np.mean(totals[m[0]]):15.2f}%" for m in models]))
    print('=' * 124)


if __name__ == '__main__':
    run_benchmark()
