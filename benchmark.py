"""
Three CNN benchmarks on MNIST — Apple M-series (osx-arm64)
  1. CNN classifier        → comparison/mnist_classification.png   (2×3)
  2. VAE reconstruction    → comparison/vae_mnist.png              (2×2)
  3. UNet denoising        → comparison/unet_mnist_denoise.png     (2×2)

Each subplot is 4×4 in. Backends: MLX · PyTorch · TensorFlow.
Batch sizes swept: 32, 128, 512.
"""

import os, time, json, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore")

import numpy as np
from datetime import datetime
from tqdm import tqdm

BATCH_SIZES = [32, 128, 512]
N_EPOCHS    = 3
LOG_BASE    = "log"
PLOT_DIR    = "comparison"

COLORS  = {"pytorch": "#EF5350", "tensorflow": "#42A5F5", "mlx": "#66BB6A"}
MARKERS = {"pytorch": "o", "tensorflow": "s", "mlx": "^"}
FWS     = ["pytorch", "tensorflow", "mlx"]

# ─── helpers ──────────────────────────────────────────────────────────────────

def ts():
    return datetime.now().strftime("%Y%m%d-%H%M%S")

def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def batches_np(X, y, batch_size, seed=42):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X)); rng.shuffle(idx)
    return [(X[idx[s:s+batch_size]].astype(np.float32),
             y[idx[s:s+batch_size]].astype(np.int64))
            for s in range(0, len(X), batch_size)]

def batches_x(X, batch_size, seed=42):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X)); rng.shuffle(idx)
    return [X[idx[s:s+batch_size]].astype(np.float32)
            for s in range(0, len(X), batch_size)]

def time_inference(fn, X, n_batch=10, n_single=50):
    fn(X[:32])
    times = []
    for _ in range(n_batch):
        t0 = time.perf_counter(); fn(X); times.append((time.perf_counter()-t0)*1e3)
    batch_ms = float(np.mean(times))
    times = []
    for _ in range(n_single):
        t0 = time.perf_counter(); fn(X[:1]); times.append((time.perf_counter()-t0)*1e3)
    return batch_ms, float(np.mean(times))

# ─── data ─────────────────────────────────────────────────────────────────────

def load_mnist():
    from torchvision.datasets import MNIST
    from torchvision import transforms
    tf = transforms.Compose([transforms.ToTensor(),
                              transforms.Normalize((0.1307,), (0.3081,))])
    tr = MNIST("./data", train=True,  download=True, transform=tf)
    te = MNIST("./data", train=False, download=True, transform=tf)
    to_np = lambda ds: (
        np.stack([ds[i][0].permute(1,2,0).numpy() for i in range(len(ds))]),
        np.array([ds[i][1] for i in range(len(ds))], dtype=np.int64),
    )
    X_tr, y_tr = to_np(tr)
    X_te, y_te = to_np(te)
    return X_tr, y_tr, X_te, y_te   # (N,28,28,1) NHWC normalised

def add_noise(X, sigma=0.3, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(X + rng.normal(0, sigma, X.shape).astype(np.float32), -3, 3)

# ══════════════════════════════════════════════════════════════════════════════
# BENCHMARK 1 — CNN Classifier
# ══════════════════════════════════════════════════════════════════════════════

def cnn_pytorch(X_tr, y_tr, X_te, y_te):
    import torch, torch.nn as nn, torch.optim as optim
    def make():
        return nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64*7*7,128), nn.ReLU(),
            nn.Dropout(0.25), nn.Linear(128,10),
        )
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    results = {}
    for bs in BATCH_SIZES:
        model = make().to(device)
        opt   = optim.Adam(model.parameters(), 1e-3)
        crit  = nn.CrossEntropyLoss()
        blist = batches_np(X_tr, y_tr, bs)
        # warmup
        model.train()
        for bx, by in blist[:3]:
            x = torch.from_numpy(bx).permute(0,3,1,2).to(device)
            y = torch.from_numpy(by).to(device)
            opt.zero_grad(); crit(model(x), y).backward(); opt.step()
        epoch_ms, loss_curve = [], []
        phase = {"data":0,"fwd":0,"bwd":0,"step":0}
        pbar = tqdm(range(N_EPOCHS), desc=f"  pytorch cnn bs={bs}", unit="ep", leave=False)
        for ep in pbar:
            t0 = time.perf_counter(); ep_loss = []
            model.train()
            for bx, by in blist:
                ta = time.perf_counter()
                x = torch.from_numpy(bx).permute(0,3,1,2).to(device)
                y = torch.from_numpy(by).to(device)
                phase["data"] += (time.perf_counter()-ta)*1e3
                tb = time.perf_counter()
                out = model(x); loss = crit(out, y)
                phase["fwd"] += (time.perf_counter()-tb)*1e3
                tc = time.perf_counter()
                opt.zero_grad(); loss.backward()
                phase["bwd"] += (time.perf_counter()-tc)*1e3
                td = time.perf_counter()
                opt.step()
                phase["step"] += (time.perf_counter()-td)*1e3
                ep_loss.append(loss.item())
            epoch_ms.append((time.perf_counter()-t0)*1e3)
            loss_curve.append(float(np.mean(ep_loss)))
            pbar.set_postfix(loss=f"{loss_curve[-1]:.4f}", epoch_ms=f"{epoch_ms[-1]:.0f}")
        model.eval()
        with torch.no_grad():
            out = model(torch.from_numpy(X_te).permute(0,3,1,2).to(device))
            acc = float((out.argmax(1)==torch.from_numpy(y_te).to(device)).float().mean()*100)
        def infer(x_np):
            with torch.no_grad():
                return model(torch.from_numpy(x_np).permute(0,3,1,2).to(device))
        bm, sm = time_inference(infer, X_te)
        nb = len(blist)*N_EPOCHS
        results[bs] = dict(epoch_ms=float(np.mean(epoch_ms)), loss_curve=loss_curve,
                           infer_batch_ms=bm, infer_single_ms=sm, test_acc=acc,
                           phase={k:v/nb for k,v in phase.items()})
        print(f"    [pytorch  cnn bs={bs}] epoch={results[bs]['epoch_ms']:.0f}ms acc={acc:.1f}%")
    return results

def cnn_tensorflow(X_tr, y_tr, X_te, y_te):
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    def make():
        m = tf.keras.Sequential([
            tf.keras.layers.Conv2D(32,3,padding="same",activation="relu",input_shape=(28,28,1)),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.Conv2D(64,3,padding="same",activation="relu"),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128,activation="relu"),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Dense(10),
        ])
        return m
    results = {}
    for bs in BATCH_SIZES:
        model = make()
        opt   = tf.keras.optimizers.Adam(1e-3)
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        blist = batches_np(X_tr, y_tr, bs)
        # warmup
        model(tf.constant(X_tr[:32]))
        @tf.function
        def step(x, y):
            with tf.GradientTape() as tape:
                l = loss_fn(y, model(x, training=True))
            opt.apply_gradients(zip(tape.gradient(l, model.trainable_variables), model.trainable_variables))
            return l
        epoch_ms, loss_curve, phase = [], [], {"fwd_bwd":0}
        pbar = tqdm(range(N_EPOCHS), desc=f"  tf      cnn bs={bs}", unit="ep", leave=False)
        for ep in pbar:
            t0 = time.perf_counter(); ep_loss = []
            for bx, by in blist:
                ta = time.perf_counter()
                l = step(tf.constant(bx), tf.constant(by, dtype=tf.int32))
                phase["fwd_bwd"] += (time.perf_counter()-ta)*1e3
                ep_loss.append(float(l))
            epoch_ms.append((time.perf_counter()-t0)*1e3)
            loss_curve.append(float(np.mean(ep_loss)))
            pbar.set_postfix(loss=f"{loss_curve[-1]:.4f}", epoch_ms=f"{epoch_ms[-1]:.0f}")
        logits = model(tf.constant(X_te), training=False)
        acc = float(np.mean(tf.argmax(logits,1).numpy()==y_te)*100)
        @tf.function
        def infer_fn(x): return model(x, training=False)
        def infer(x_np): return infer_fn(tf.constant(x_np))
        bm, sm = time_inference(infer, X_te)
        nb = len(blist)*N_EPOCHS
        results[bs] = dict(epoch_ms=float(np.mean(epoch_ms)), loss_curve=loss_curve,
                           infer_batch_ms=bm, infer_single_ms=sm, test_acc=acc,
                           phase={k:v/nb for k,v in phase.items()})
        print(f"    [tf       cnn bs={bs}] epoch={results[bs]['epoch_ms']:.0f}ms acc={acc:.1f}%")
    return results

def cnn_mlx(X_tr, y_tr, X_te, y_te):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1=nn.Conv2d(1,32,3,padding=1); self.conv2=nn.Conv2d(32,64,3,padding=1)
            self.pool=nn.MaxPool2d(2); self.fc1=nn.Linear(64*7*7,128)
            self.fc2=nn.Linear(128,10); self.drop=nn.Dropout(0.25)
        def __call__(self, x, training=False):
            x=self.pool(nn.relu(self.conv1(x))); x=self.pool(nn.relu(self.conv2(x)))
            x=x.reshape(x.shape[0],-1); x=nn.relu(self.fc1(x))
            if training: x=self.drop(x)
            return self.fc2(x)

    results = {}
    for bs in BATCH_SIZES:
        model = CNN(); opt = optim.Adam(learning_rate=1e-3)
        def loss_fn(model, x, y):
            return mx.mean(nn.losses.cross_entropy(model(x,training=True), mx.array(y).astype(mx.int32)))
        grad_fn = nn.value_and_grad(model, loss_fn)
        blist = batches_np(X_tr, y_tr, bs)
        for bx, by in blist[:3]:
            l, g = grad_fn(model, mx.array(bx), by); opt.update(model, g); mx.eval(model.parameters(), opt.state)
        epoch_ms, loss_curve, phase = [], [], {"grad":0,"step":0}
        pbar = tqdm(range(N_EPOCHS), desc=f"  mlx     cnn bs={bs}", unit="ep", leave=False)
        for ep in pbar:
            t0 = time.perf_counter(); ep_loss = []
            for bx, by in blist:
                ta = time.perf_counter()
                l, g = grad_fn(model, mx.array(bx), by); mx.eval(l, g)
                phase["grad"] += (time.perf_counter()-ta)*1e3
                tb = time.perf_counter()
                opt.update(model, g); mx.eval(model.parameters(), opt.state)
                phase["step"] += (time.perf_counter()-tb)*1e3
                ep_loss.append(float(l.item()))
            epoch_ms.append((time.perf_counter()-t0)*1e3)
            loss_curve.append(float(np.mean(ep_loss)))
            pbar.set_postfix(loss=f"{loss_curve[-1]:.4f}", epoch_ms=f"{epoch_ms[-1]:.0f}")
        out = model(mx.array(X_te)); mx.eval(out)
        acc = float(np.mean(np.array(out.argmax(1).tolist())==y_te)*100)
        def infer(x_np):
            r = model(mx.array(x_np)); mx.eval(r); return r
        bm, sm = time_inference(infer, X_te)
        nb = len(blist)*N_EPOCHS
        results[bs] = dict(epoch_ms=float(np.mean(epoch_ms)), loss_curve=loss_curve,
                           infer_batch_ms=bm, infer_single_ms=sm, test_acc=acc,
                           phase={k:v/nb for k,v in phase.items()})
        print(f"    [mlx      cnn bs={bs}] epoch={results[bs]['epoch_ms']:.0f}ms acc={acc:.1f}%")
    return results

# ══════════════════════════════════════════════════════════════════════════════
# BENCHMARK 2 — VAE
# ══════════════════════════════════════════════════════════════════════════════

LATENT_DIM = 16

def vae_pytorch(X_tr, X_te):
    import torch, torch.nn as nn, torch.optim as optim
    import torch.nn.functional as F

    class VAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Conv2d(1,32,3,stride=2,padding=1), nn.ReLU(),
                nn.Conv2d(32,64,3,stride=2,padding=1), nn.ReLU(),
                nn.Flatten())
            self.mu  = nn.Linear(64*7*7, LATENT_DIM)
            self.lv  = nn.Linear(64*7*7, LATENT_DIM)
            self.dec_fc = nn.Linear(LATENT_DIM, 64*7*7)
            self.dec = nn.Sequential(
                nn.ConvTranspose2d(64,32,3,stride=2,padding=1,output_padding=1), nn.ReLU(),
                nn.ConvTranspose2d(32,1,3,stride=2,padding=1,output_padding=1), nn.Tanh())
        def encode(self, x): h=self.enc(x); return self.mu(h), self.lv(h)
        def decode(self, z): return self.dec(self.dec_fc(z).view(-1,64,7,7))
        def forward(self, x):
            mu,lv = self.encode(x)
            z = mu + torch.exp(0.5*lv)*torch.randn_like(mu)
            return self.decode(z), mu, lv

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    results = {}
    for bs in BATCH_SIZES:
        model = VAE().to(device); opt = optim.Adam(model.parameters(), 1e-3)
        blist = batches_x(X_tr, bs)
        # warmup
        model.train()
        for bx in blist[:3]:
            x = torch.from_numpy(bx).permute(0,3,1,2).to(device)
            recon,mu,lv = model(x)
            loss = F.mse_loss(recon,x) - 0.5*torch.mean(1+lv-mu**2-torch.exp(lv))
            opt.zero_grad(); loss.backward(); opt.step()
        epoch_ms, loss_curve = [], []
        phase = {"encode":0,"decode":0,"bwd":0}
        pbar = tqdm(range(N_EPOCHS), desc=f"  pytorch vae bs={bs}", unit="ep", leave=False)
        for ep in pbar:
            t0 = time.perf_counter(); ep_loss=[]
            model.train()
            for bx in blist:
                x = torch.from_numpy(bx).permute(0,3,1,2).to(device)
                ta=time.perf_counter(); h=model.enc(x); mu=model.mu(h); lv=model.lv(h)
                z=mu+torch.exp(0.5*lv)*torch.randn_like(mu)
                phase["encode"]+=(time.perf_counter()-ta)*1e3
                tb=time.perf_counter(); recon=model.decode(z)
                phase["decode"]+=(time.perf_counter()-tb)*1e3
                loss=F.mse_loss(recon,x)-0.5*torch.mean(1+lv-mu**2-torch.exp(lv))
                tc=time.perf_counter(); opt.zero_grad(); loss.backward(); opt.step()
                phase["bwd"]+=(time.perf_counter()-tc)*1e3
                ep_loss.append(loss.item())
            epoch_ms.append((time.perf_counter()-t0)*1e3)
            loss_curve.append(float(np.mean(ep_loss)))
            pbar.set_postfix(loss=f"{loss_curve[-1]:.4f}", epoch_ms=f"{epoch_ms[-1]:.0f}")
        model.eval()
        def infer(x_np):
            with torch.no_grad():
                x=torch.from_numpy(x_np).permute(0,3,1,2).to(device)
                return model(x)[0]
        bm, sm = time_inference(infer, X_te)
        nb=len(blist)*N_EPOCHS
        results[bs]=dict(epoch_ms=float(np.mean(epoch_ms)),loss_curve=loss_curve,
                         infer_batch_ms=bm,infer_single_ms=sm,
                         phase={k:v/nb for k,v in phase.items()})
        print(f"    [pytorch  vae bs={bs}] epoch={results[bs]['epoch_ms']:.0f}ms loss={loss_curve[-1]:.4f}")
    return results

def vae_tensorflow(X_tr, X_te):
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")

    class VAE(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.enc = tf.keras.Sequential([
                tf.keras.layers.Conv2D(32,3,strides=2,padding="same",activation="relu"),
                tf.keras.layers.Conv2D(64,3,strides=2,padding="same",activation="relu"),
                tf.keras.layers.Flatten()])
            self.mu_layer  = tf.keras.layers.Dense(LATENT_DIM)
            self.lv_layer  = tf.keras.layers.Dense(LATENT_DIM)
            self.dec_fc    = tf.keras.layers.Dense(64*7*7)
            self.dec = tf.keras.Sequential([
                tf.keras.layers.Reshape((7,7,64)),
                tf.keras.layers.Conv2DTranspose(32,3,strides=2,padding="same",activation="relu"),
                tf.keras.layers.Conv2DTranspose(1,3,strides=2,padding="same",activation="tanh")])
        def encode(self, x): h=self.enc(x); return self.mu_layer(h), self.lv_layer(h)
        def decode(self, z): return self.dec(self.dec_fc(z))
        def call(self, x, training=False):
            mu,lv=self.encode(x)
            z=mu+tf.exp(0.5*lv)*tf.random.normal(tf.shape(mu))
            return self.decode(z), mu, lv

    results = {}
    for bs in BATCH_SIZES:
        opt = tf.keras.optimizers.Adam(1e-3)
        model = VAE()
        blist = batches_x(X_tr, bs)
        model(tf.constant(X_tr[:32]))  # build

        @tf.function
        def step(x):
            with tf.GradientTape() as tape:
                recon,mu,lv = model(x, training=True)
                loss = tf.reduce_mean(tf.square(recon-x)) - 0.5*tf.reduce_mean(1+lv-mu**2-tf.exp(lv))
            opt.apply_gradients(zip(tape.gradient(loss,model.trainable_variables),model.trainable_variables))
            return loss

        epoch_ms, loss_curve, phase = [], [], {"fwd_bwd":0}
        pbar = tqdm(range(N_EPOCHS), desc=f"  tf      vae bs={bs}", unit="ep", leave=False)
        for ep in pbar:
            t0=time.perf_counter(); ep_loss=[]
            for bx in blist:
                ta=time.perf_counter()
                l=step(tf.constant(bx))
                phase["fwd_bwd"]+=(time.perf_counter()-ta)*1e3
                ep_loss.append(float(l))
            epoch_ms.append((time.perf_counter()-t0)*1e3)
            loss_curve.append(float(np.mean(ep_loss)))
            pbar.set_postfix(loss=f"{loss_curve[-1]:.4f}", epoch_ms=f"{epoch_ms[-1]:.0f}")
        @tf.function
        def infer_fn(x): recon,_,_=model(x,training=False); return recon
        def infer(x_np): return infer_fn(tf.constant(x_np))
        bm,sm = time_inference(infer, X_te)
        nb=len(blist)*N_EPOCHS
        results[bs]=dict(epoch_ms=float(np.mean(epoch_ms)),loss_curve=loss_curve,
                         infer_batch_ms=bm,infer_single_ms=sm,
                         phase={k:v/nb for k,v in phase.items()})
        print(f"    [tf       vae bs={bs}] epoch={results[bs]['epoch_ms']:.0f}ms loss={loss_curve[-1]:.4f}")
    return results

def vae_mlx(X_tr, X_te):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    class VAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc1=nn.Conv2d(1,32,3,stride=2,padding=1)
            self.enc2=nn.Conv2d(32,64,3,stride=2,padding=1)
            self.mu_l=nn.Linear(64*7*7,LATENT_DIM)
            self.lv_l=nn.Linear(64*7*7,LATENT_DIM)
            self.dec_fc=nn.Linear(LATENT_DIM,64*7*7)
            self.up=nn.Upsample(scale_factor=2)
            self.dec1=nn.Conv2d(64,32,3,padding=1)
            self.dec2=nn.Conv2d(32,1,3,padding=1)

        def encode(self, x):
            h=nn.relu(self.enc1(x)); h=nn.relu(self.enc2(h))
            h=h.reshape(h.shape[0],-1)
            return self.mu_l(h), self.lv_l(h)

        def decode(self, z):
            h=self.dec_fc(z).reshape(z.shape[0],7,7,64)
            h=nn.relu(self.up(h))   # 7→14
            h=nn.relu(self.dec1(h)) # conv, stays 14
            h=nn.relu(self.up(h))   # 14→28
            h=self.dec2(h)          # conv, stays 28
            return mx.tanh(h)

        def __call__(self, x):
            mu,lv=self.encode(x)
            z=mu+mx.exp(0.5*lv)*mx.random.normal(mu.shape)
            return self.decode(z), mu, lv

    results = {}
    for bs in BATCH_SIZES:
        model = VAE(); opt = optim.Adam(learning_rate=1e-3)

        def loss_fn(model, x):
            recon,mu,lv=model(x)
            recon_loss=mx.mean(mx.square(recon-x))
            kl=mx.mean(-0.5*(1+lv-mx.square(mu)-mx.exp(lv)))
            return recon_loss+kl

        grad_fn = nn.value_and_grad(model, loss_fn)
        blist = batches_x(X_tr, bs)
        for bx in blist[:3]:
            l,g=grad_fn(model,mx.array(bx)); opt.update(model,g); mx.eval(model.parameters(),opt.state)

        epoch_ms, loss_curve, phase = [], [], {"grad":0,"step":0}
        pbar = tqdm(range(N_EPOCHS), desc=f"  mlx     vae bs={bs}", unit="ep", leave=False)
        for ep in pbar:
            t0=time.perf_counter(); ep_loss=[]
            for bx in blist:
                ta=time.perf_counter()
                l,g=grad_fn(model,mx.array(bx)); mx.eval(l,g)
                phase["grad"]+=(time.perf_counter()-ta)*1e3
                tb=time.perf_counter()
                opt.update(model,g); mx.eval(model.parameters(),opt.state)
                phase["step"]+=(time.perf_counter()-tb)*1e3
                ep_loss.append(float(l.item()))
            epoch_ms.append((time.perf_counter()-t0)*1e3)
            loss_curve.append(float(np.mean(ep_loss)))
            pbar.set_postfix(loss=f"{loss_curve[-1]:.4f}", epoch_ms=f"{epoch_ms[-1]:.0f}")
        def infer(x_np):
            r,_,_=model(mx.array(x_np)); mx.eval(r); return r
        bm,sm=time_inference(infer,X_te)
        nb=len(blist)*N_EPOCHS
        results[bs]=dict(epoch_ms=float(np.mean(epoch_ms)),loss_curve=loss_curve,
                         infer_batch_ms=bm,infer_single_ms=sm,
                         phase={k:v/nb for k,v in phase.items()})
        print(f"    [mlx      vae bs={bs}] epoch={results[bs]['epoch_ms']:.0f}ms loss={loss_curve[-1]:.4f}")
    return results

# ══════════════════════════════════════════════════════════════════════════════
# BENCHMARK 3 — UNet Denoising
# ══════════════════════════════════════════════════════════════════════════════

def unet_pytorch(X_tr, X_te, X_tr_noisy, X_te_noisy):
    import torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim

    class DoubleConv(nn.Module):
        def __init__(self, ic, oc):
            super().__init__()
            self.net=nn.Sequential(nn.Conv2d(ic,oc,3,padding=1),nn.ReLU(),
                                   nn.Conv2d(oc,oc,3,padding=1),nn.ReLU())
        def forward(self,x): return self.net(x)

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.d1=DoubleConv(1,32); self.d2=DoubleConv(32,64)
            self.bot=DoubleConv(64,128)
            self.u1=DoubleConv(128+64,64); self.u2=DoubleConv(64+32,32)
            self.out=nn.Conv2d(32,1,1); self.pool=nn.MaxPool2d(2)
        def forward(self, x):
            s1=self.d1(x); s2=self.d2(self.pool(s1))
            b=self.bot(self.pool(s2))
            u=F.interpolate(b,scale_factor=2,mode="nearest")
            u=self.u1(torch.cat([u,s2],1))
            u=F.interpolate(u,scale_factor=2,mode="nearest")
            return self.out(self.u2(torch.cat([u,s1],1)))

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    results = {}
    for bs in BATCH_SIZES:
        model = UNet().to(device); opt = optim.Adam(model.parameters(), 1e-3)
        crit  = nn.MSELoss()
        pairs = [(X_tr_noisy[i:i+bs].astype(np.float32), X_tr[i:i+bs].astype(np.float32))
                 for i in range(0, len(X_tr)-bs, bs)]
        # warmup
        model.train()
        for bx, by in pairs[:3]:
            x=torch.from_numpy(bx).permute(0,3,1,2).to(device)
            y=torch.from_numpy(by).permute(0,3,1,2).to(device)
            opt.zero_grad(); crit(model(x),y).backward(); opt.step()
        epoch_ms, loss_curve, phase = [], [], {"enc":0,"dec":0,"bwd":0}
        pbar = tqdm(range(N_EPOCHS), desc=f"  pytorch unet bs={bs}", unit="ep", leave=False)
        for ep in pbar:
            t0=time.perf_counter(); ep_loss=[]
            model.train()
            for bx, by in pairs:
                x=torch.from_numpy(bx).permute(0,3,1,2).to(device)
                y=torch.from_numpy(by).permute(0,3,1,2).to(device)
                ta=time.perf_counter()
                s1=model.d1(x); s2=model.d2(model.pool(s1)); b=model.bot(model.pool(s2))
                phase["enc"]+=(time.perf_counter()-ta)*1e3
                tb=time.perf_counter()
                import torch.nn.functional as F2
                u=F2.interpolate(b,scale_factor=2,mode="nearest")
                u=model.u1(torch.cat([u,s2],1))
                u=F2.interpolate(u,scale_factor=2,mode="nearest")
                out=model.out(model.u2(torch.cat([u,s1],1)))
                phase["dec"]+=(time.perf_counter()-tb)*1e3
                loss=crit(out,y)
                tc=time.perf_counter(); opt.zero_grad(); loss.backward(); opt.step()
                phase["bwd"]+=(time.perf_counter()-tc)*1e3
                ep_loss.append(loss.item())
            epoch_ms.append((time.perf_counter()-t0)*1e3)
            loss_curve.append(float(np.mean(ep_loss)))
            pbar.set_postfix(loss=f"{loss_curve[-1]:.4f}", epoch_ms=f"{epoch_ms[-1]:.0f}")
        model.eval()
        def infer(x_np):
            with torch.no_grad():
                return model(torch.from_numpy(x_np).permute(0,3,1,2).to(device))
        bm,sm=time_inference(infer,X_te_noisy)
        nb=len(pairs)*N_EPOCHS
        results[bs]=dict(epoch_ms=float(np.mean(epoch_ms)),loss_curve=loss_curve,
                         infer_batch_ms=bm,infer_single_ms=sm,
                         phase={k:v/nb for k,v in phase.items()})
        print(f"    [pytorch  unet bs={bs}] epoch={results[bs]['epoch_ms']:.0f}ms loss={loss_curve[-1]:.4f}")
    return results

def unet_tensorflow(X_tr, X_te, X_tr_noisy, X_te_noisy):
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")

    def make_unet():
        def dconv(x, filters):
            x=tf.keras.layers.Conv2D(filters,3,padding="same",activation="relu")(x)
            return tf.keras.layers.Conv2D(filters,3,padding="same",activation="relu")(x)
        inp=tf.keras.Input((28,28,1))
        s1=dconv(inp,32)
        s2=dconv(tf.keras.layers.MaxPooling2D(2)(s1),64)
        b=dconv(tf.keras.layers.MaxPooling2D(2)(s2),128)
        u=tf.keras.layers.UpSampling2D(2)(b)
        u=dconv(tf.keras.layers.Concatenate()([u,s2]),64)
        u=tf.keras.layers.UpSampling2D(2)(u)
        u=dconv(tf.keras.layers.Concatenate()([u,s1]),32)
        out=tf.keras.layers.Conv2D(1,1)(u)
        return tf.keras.Model(inp,out)

    results = {}
    for bs in BATCH_SIZES:
        model = make_unet(); opt = tf.keras.optimizers.Adam(1e-3)
        loss_fn = tf.keras.losses.MeanSquaredError()
        pairs = [(X_tr_noisy[i:i+bs].astype(np.float32), X_tr[i:i+bs].astype(np.float32))
                 for i in range(0, len(X_tr)-bs, bs)]
        model(tf.constant(X_tr[:32]))  # build

        @tf.function
        def step(x, y):
            with tf.GradientTape() as tape:
                l=loss_fn(y, model(x, training=True))
            opt.apply_gradients(zip(tape.gradient(l,model.trainable_variables),model.trainable_variables))
            return l

        epoch_ms, loss_curve, phase = [], [], {"fwd_bwd":0}
        pbar = tqdm(range(N_EPOCHS), desc=f"  tf      unet bs={bs}", unit="ep", leave=False)
        for ep in pbar:
            t0=time.perf_counter(); ep_loss=[]
            for bx,by in pairs:
                ta=time.perf_counter()
                l=step(tf.constant(bx),tf.constant(by))
                phase["fwd_bwd"]+=(time.perf_counter()-ta)*1e3
                ep_loss.append(float(l))
            epoch_ms.append((time.perf_counter()-t0)*1e3)
            loss_curve.append(float(np.mean(ep_loss)))
            pbar.set_postfix(loss=f"{loss_curve[-1]:.4f}", epoch_ms=f"{epoch_ms[-1]:.0f}")
        @tf.function
        def infer_fn(x): return model(x,training=False)
        def infer(x_np): return infer_fn(tf.constant(x_np))
        bm,sm=time_inference(infer,X_te_noisy)
        nb=len(pairs)*N_EPOCHS
        results[bs]=dict(epoch_ms=float(np.mean(epoch_ms)),loss_curve=loss_curve,
                         infer_batch_ms=bm,infer_single_ms=sm,
                         phase={k:v/nb for k,v in phase.items()})
        print(f"    [tf       unet bs={bs}] epoch={results[bs]['epoch_ms']:.0f}ms loss={loss_curve[-1]:.4f}")
    return results

def unet_mlx(X_tr, X_te, X_tr_noisy, X_te_noisy):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    class DConv(nn.Module):
        def __init__(self,ic,oc):
            super().__init__()
            self.c1=nn.Conv2d(ic,oc,3,padding=1); self.c2=nn.Conv2d(oc,oc,3,padding=1)
        def __call__(self,x):
            return nn.relu(self.c2(nn.relu(self.c1(x))))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.d1=DConv(1,32); self.d2=DConv(32,64); self.bot=DConv(64,128)
            self.u1=DConv(128+64,64); self.u2=DConv(64+32,32)
            self.out=nn.Conv2d(32,1,1); self.pool=nn.MaxPool2d(2)
            self.up=nn.Upsample(scale_factor=2)
        def __call__(self,x):
            s1=self.d1(x); s2=self.d2(self.pool(s1)); b=self.bot(self.pool(s2))
            u=self.up(b); u=self.u1(mx.concatenate([u,s2],axis=-1))
            u=self.up(u); u=self.u2(mx.concatenate([u,s1],axis=-1))
            return self.out(u)

    results = {}
    for bs in BATCH_SIZES:
        model = UNet(); opt = optim.Adam(learning_rate=1e-3)
        pairs = [(X_tr_noisy[i:i+bs].astype(np.float32), X_tr[i:i+bs].astype(np.float32))
                 for i in range(0, len(X_tr)-bs, bs)]

        def loss_fn(model, xn, xc):
            return mx.mean(mx.square(model(xn)-xc))

        grad_fn=nn.value_and_grad(model,loss_fn)
        for bx,by in pairs[:3]:
            l,g=grad_fn(model,mx.array(bx),mx.array(by))
            opt.update(model,g); mx.eval(model.parameters(),opt.state)

        epoch_ms, loss_curve, phase = [], [], {"grad":0,"step":0}
        pbar = tqdm(range(N_EPOCHS), desc=f"  mlx     unet bs={bs}", unit="ep", leave=False)
        for ep in pbar:
            t0=time.perf_counter(); ep_loss=[]
            for bx,by in pairs:
                ta=time.perf_counter()
                l,g=grad_fn(model,mx.array(bx),mx.array(by)); mx.eval(l,g)
                phase["grad"]+=(time.perf_counter()-ta)*1e3
                tb=time.perf_counter()
                opt.update(model,g); mx.eval(model.parameters(),opt.state)
                phase["step"]+=(time.perf_counter()-tb)*1e3
                ep_loss.append(float(l.item()))
            epoch_ms.append((time.perf_counter()-t0)*1e3)
            loss_curve.append(float(np.mean(ep_loss)))
            pbar.set_postfix(loss=f"{loss_curve[-1]:.4f}", epoch_ms=f"{epoch_ms[-1]:.0f}")
        def infer(x_np):
            r=model(mx.array(x_np)); mx.eval(r); return r
        bm,sm=time_inference(infer,X_te_noisy)
        nb=len(pairs)*N_EPOCHS
        results[bs]=dict(epoch_ms=float(np.mean(epoch_ms)),loss_curve=loss_curve,
                         infer_batch_ms=bm,infer_single_ms=sm,
                         phase={k:v/nb for k,v in phase.items()})
        print(f"    [mlx      unet bs={bs}] epoch={results[bs]['epoch_ms']:.0f}ms loss={loss_curve[-1]:.4f}")
    return results

# ══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

def _style_ax(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
    ax.set_xlabel(xlabel, fontsize=9); ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=8); ax.grid(True, alpha=0.25)
    ax.spines[["top","right"]].set_visible(False)

def _legend(ax): ax.legend(fontsize=8, framealpha=0.7)

def _pie(ax, phase_dict, fw, title):
    import colorsys
    labels = list(phase_dict.keys())
    vals   = [phase_dict[k] for k in labels]
    base   = COLORS[fw]
    r,g,b  = tuple(int(base[i:i+2],16)/255 for i in (1,3,5))
    h,l,s  = colorsys.rgb_to_hls(r,g,b)
    clrs   = [colorsys.hls_to_rgb(h, 0.35+0.3*(i/max(len(labels)-1,1)), s) for i in range(len(labels))]
    ax.pie(vals, labels=labels, autopct="%1.0f%%", colors=clrs,
           startangle=90, wedgeprops={"edgecolor":"white","linewidth":1.5},
           textprops={"fontsize":8})
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)

def plot_classification(all_results, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fws = [fw for fw in FWS if fw in all_results]
    bs_labels = [str(bs) for bs in BATCH_SIZES]

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    fig.patch.set_facecolor("#FAFAFA")

    # [0,0] Epoch time vs batch size  (lower = better)
    ax = axes[0,0]
    for fw in fws:
        ax.plot(bs_labels, [all_results[fw][bs]["epoch_ms"] for bs in BATCH_SIZES],
                marker=MARKERS[fw], color=COLORS[fw], linewidth=2, markersize=7, label=fw)
    _style_ax(ax, "Epoch Train Time vs Batch Size\n(↓ lower is better)", "Batch size", "ms / epoch")
    _legend(ax)

    # [0,1] Inference latency (lower = better)
    ax = axes[0,1]
    x = np.arange(len(fws)); w = 0.3
    for i, bs in enumerate(BATCH_SIZES):
        batch_vals = [all_results[fw][bs]["infer_batch_ms"] for fw in fws]
        ax.bar(x + (i-1)*w, batch_vals, w, label=f"bs={bs}",
               color=[COLORS[fw] for fw in fws], alpha=0.6+0.2*i, edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(fws, fontsize=8)
    _style_ax(ax, "Full-Batch Inference Latency\n(↓ lower is better)", "Framework", "ms (10k samples)")
    ax.legend(fontsize=7)

    # [0,2] Test accuracy (higher = better)
    ax = axes[0,2]
    for fw in fws:
        accs = [all_results[fw][bs]["test_acc"] for bs in BATCH_SIZES]
        ax.plot(bs_labels, accs, marker=MARKERS[fw], color=COLORS[fw],
                linewidth=2, markersize=7, label=fw)
    ax.set_ylim(95, 100)
    _style_ax(ax, "Test Accuracy vs Batch Size\n(↑ higher is better)", "Batch size", "accuracy (%)")
    _legend(ax)

    # [1,0–2] Bottleneck pie per framework
    for col, fw in enumerate(fws):
        phase = all_results[fw][128].get("phase", {})
        _pie(axes[1, col], phase, fw, f"{fw.capitalize()} Bottleneck\n(batch=128, ms/batch)")

    fig.suptitle("MNIST CNN Classifier Benchmark — MLX · PyTorch · TensorFlow\nApple M-series · osx-arm64",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved → {path}")

def plot_vae(all_results, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fws = [fw for fw in FWS if fw in all_results]
    bs_labels = [str(bs) for bs in BATCH_SIZES]

    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    fig.patch.set_facecolor("#FAFAFA")

    # [0,0] Epoch time vs batch size
    ax = axes[0,0]
    for fw in fws:
        ax.plot(bs_labels, [all_results[fw][bs]["epoch_ms"] for bs in BATCH_SIZES],
                marker=MARKERS[fw], color=COLORS[fw], linewidth=2, markersize=7, label=fw)
    _style_ax(ax, "VAE Epoch Train Time vs Batch Size\n(↓ lower is better)", "Batch size", "ms / epoch")
    _legend(ax)

    # [0,1] Reconstruction loss curve (lower = better) at bs=128
    ax = axes[0,1]
    for fw in fws:
        curve = all_results[fw][128]["loss_curve"]
        ax.plot(range(1, len(curve)+1), curve, marker=MARKERS[fw],
                color=COLORS[fw], linewidth=2, markersize=7, label=fw)
    _style_ax(ax, "VAE Reconstruction Loss (batch=128)\n(↓ lower is better)", "Epoch", "ELBO loss")
    _legend(ax)

    # [1,0] Inference latency grouped bar (lower = better)
    ax = axes[1,0]
    x = np.arange(len(fws)); w = 0.3
    for i, bs in enumerate(BATCH_SIZES):
        ax.bar(x + (i-1)*w, [all_results[fw][bs]["infer_batch_ms"] for fw in fws],
               w, label=f"bs={bs}", color=[COLORS[fw] for fw in fws], alpha=0.6+0.2*i, edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(fws, fontsize=8)
    _style_ax(ax, "VAE Encode+Decode Latency\n(↓ lower is better)", "Framework", "ms (10k samples)")
    ax.legend(fontsize=7)

    # [1,1] Bottleneck pie — pick the framework with most diversity (pytorch)
    dominant = fws[0]
    phase = all_results[dominant][128].get("phase", {})
    _pie(axes[1,1], phase, dominant, f"{dominant.capitalize()} VAE Bottleneck\n(batch=128, ms/batch)")

    fig.suptitle("MNIST VAE Benchmark — MLX · PyTorch · TensorFlow\nApple M-series · osx-arm64",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved → {path}")

def plot_unet(all_results, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fws = [fw for fw in FWS if fw in all_results]
    bs_labels = [str(bs) for bs in BATCH_SIZES]

    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    fig.patch.set_facecolor("#FAFAFA")

    # [0,0] Epoch time vs batch size
    ax = axes[0,0]
    for fw in fws:
        ax.plot(bs_labels, [all_results[fw][bs]["epoch_ms"] for bs in BATCH_SIZES],
                marker=MARKERS[fw], color=COLORS[fw], linewidth=2, markersize=7, label=fw)
    _style_ax(ax, "UNet Epoch Train Time vs Batch Size\n(↓ lower is better)", "Batch size", "ms / epoch")
    _legend(ax)

    # [0,1] Denoising loss curve at bs=128
    ax = axes[0,1]
    for fw in fws:
        curve = all_results[fw][128]["loss_curve"]
        ax.plot(range(1, len(curve)+1), curve, marker=MARKERS[fw],
                color=COLORS[fw], linewidth=2, markersize=7, label=fw)
    _style_ax(ax, "UNet Denoising Loss (batch=128)\n(↓ lower is better)", "Epoch", "MSE loss")
    _legend(ax)

    # [1,0] Inference latency
    ax = axes[1,0]
    x = np.arange(len(fws)); w = 0.3
    for i, bs in enumerate(BATCH_SIZES):
        ax.bar(x + (i-1)*w, [all_results[fw][bs]["infer_batch_ms"] for fw in fws],
               w, label=f"bs={bs}", color=[COLORS[fw] for fw in fws], alpha=0.6+0.2*i, edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(fws, fontsize=8)
    _style_ax(ax, "UNet Inference Latency\n(↓ lower is better)", "Framework", "ms (10k samples)")
    ax.legend(fontsize=7)

    # [1,1] Bottleneck pie
    dominant = fws[0]
    phase = all_results[dominant][128].get("phase", {})
    _pie(axes[1,1], phase, dominant, f"{dominant.capitalize()} UNet Bottleneck\n(batch=128, ms/batch)")

    fig.suptitle("MNIST UNet Denoising Benchmark — MLX · PyTorch · TensorFlow\nApple M-series · osx-arm64",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved → {path}")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def load_existing(benchmark, framework, run_id=None):
    """Load the most recent saved results for a given benchmark+framework."""
    base = os.path.join(LOG_BASE, benchmark, framework)
    if not os.path.isdir(base):
        return None
    runs = sorted(os.listdir(base))
    if not runs:
        return None
    chosen = run_id if (run_id and run_id in runs) else runs[-1]
    path = os.path.join(base, chosen, "results.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        raw = json.load(f)
    # keys are stored as strings; convert back to int
    return {int(k): v for k, v in raw.items()}


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="CNN/VAE/UNet benchmark on MNIST",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--benchmarks", "-b", nargs="+",
        choices=["cnn", "vae", "unet"], default=["cnn", "vae", "unet"],
        metavar="BENCH",
        help="Benchmarks to run: cnn  vae  unet  (default: all)\n"
             "Example: -b cnn vae",
    )
    parser.add_argument(
        "--frameworks", "-f", nargs="+",
        choices=["pytorch", "tensorflow", "mlx"], default=["pytorch", "tensorflow", "mlx"],
        metavar="FW",
        help="Frameworks to run: pytorch  tensorflow  mlx  (default: all)\n"
             "Example: -f mlx pytorch",
    )
    parser.add_argument(
        "--plot-only", action="store_true",
        help="Skip training; load most recent saved results and regenerate plots.",
    )
    args = parser.parse_args()

    run_benchmarks = set(args.benchmarks)
    run_frameworks = set(args.frameworks)

    print("="*65)
    print("  CNN / VAE / UNet Benchmark  ·  MNIST  ·  Apple M-series")
    print(f"  Benchmarks : {', '.join(sorted(run_benchmarks))}")
    print(f"  Frameworks : {', '.join(sorted(run_frameworks))}")
    if args.plot_only:
        print("  Mode       : plot-only (loading saved results)")
    print("="*65)

    X_tr = y_tr = X_te = y_te = X_tr_noisy = X_te_noisy = None
    if not args.plot_only:
        X_tr, y_tr, X_te, y_te = load_mnist()
        X_tr_noisy = add_noise(X_tr); X_te_noisy = add_noise(X_te, seed=1)
        print(f"  Data: train={X_tr.shape}  test={X_te.shape}\n")

    run_id = ts()

    # helper: run or load one framework within a benchmark
    def run_or_load(bench, name, runner_fn, runner_args):
        if args.plot_only or name not in run_frameworks:
            res = load_existing(bench, name)
            if res is not None:
                print(f"  [{name}] loaded from cache")
            else:
                print(f"  [{name}] no cached results, skipping")
            return res
        try:
            res = runner_fn(*runner_args)
            save_json(os.path.join(LOG_BASE, bench, name, run_id, "results.json"),
                      {str(k): v for k, v in res.items()})
            return res
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"  [SKIP] {name}: {e}")
            return None

    # ── 1. CNN ───────────────────────────────────────────────────────────────
    cnn_results = {}
    if "cnn" in run_benchmarks or args.plot_only:
        print("\n" + "━"*65)
        print("  BENCHMARK 1 — CNN CLASSIFIER")
        print("━"*65)
        if not args.plot_only and X_tr is None:
            X_tr, y_tr, X_te, y_te = load_mnist()
        for name, runner in [("pytorch",cnn_pytorch),("tensorflow",cnn_tensorflow),("mlx",cnn_mlx)]:
            print(f"\n  [{name}]")
            res = run_or_load("cnn", name, runner,
                              (X_tr, y_tr, X_te, y_te) if not args.plot_only else ())
            if res: cnn_results[name] = res

    # ── 2. VAE ───────────────────────────────────────────────────────────────
    vae_results = {}
    if "vae" in run_benchmarks or args.plot_only:
        print("\n" + "━"*65)
        print("  BENCHMARK 2 — VAE RECONSTRUCTION")
        print("━"*65)
        if not args.plot_only and X_tr is None:
            X_tr, y_tr, X_te, y_te = load_mnist()
        for name, runner in [("pytorch",vae_pytorch),("tensorflow",vae_tensorflow),("mlx",vae_mlx)]:
            print(f"\n  [{name}]")
            res = run_or_load("vae", name, runner,
                              (X_tr, X_te) if not args.plot_only else ())
            if res: vae_results[name] = res

    # ── 3. UNet ──────────────────────────────────────────────────────────────
    unet_results = {}
    if "unet" in run_benchmarks or args.plot_only:
        print("\n" + "━"*65)
        print("  BENCHMARK 3 — UNET DENOISING")
        print("━"*65)
        if not args.plot_only and X_tr is None:
            X_tr, y_tr, X_te, y_te = load_mnist()
            X_tr_noisy = add_noise(X_tr); X_te_noisy = add_noise(X_te, seed=1)
        for name, runner in [("pytorch",unet_pytorch),("tensorflow",unet_tensorflow),("mlx",unet_mlx)]:
            print(f"\n  [{name}]")
            res = run_or_load("unet", name, runner,
                              (X_tr, X_te, X_tr_noisy, X_te_noisy) if not args.plot_only else ())
            if res: unet_results[name] = res

    # ── Plots ────────────────────────────────────────────────────────────────
    print("\n" + "━"*65)
    print("  GENERATING PLOTS")
    print("━"*65)
    if cnn_results:
        plot_classification(cnn_results, os.path.join(PLOT_DIR, "mnist_classification.png"))
    if vae_results:
        plot_vae(vae_results, os.path.join(PLOT_DIR, "vae_mnist.png"))
    if unet_results:
        plot_unet(unet_results, os.path.join(PLOT_DIR, "unet_mnist_denoise.png"))

    print("\n  Done.")

if __name__ == "__main__":
    main()
