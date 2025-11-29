import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader
from datasets import load_dataset
from PIL import Image

# -------------------------
# Load HF Pokemon Dataset
# -------------------------
dataset = load_dataset("huggan/pokemon", split="train")

# Cast image column if needed — sometimes dataset uses HF Image feature.
# If not already Image type, you may need to map and convert manually.

# Define transforms (resize + to tensor + normalization)
img_size = 64  # adjust based on dataset images
transform = T.Compose([
    T.Resize((img_size, img_size)),
    T.CenterCrop(img_size),
    T.ToTensor(),
    T.Normalize([0.5]*3, [0.5]*3)  # assuming RGB images
])

class HFImageDataset(torch.utils.data.Dataset):
    def __init__(self, hf_ds, transform=None):
        self.ds = hf_ds
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        img = item["image"]
        if isinstance(img, Image.Image):
            img = img.convert("RGB")
        else:
            # if it's array-like, convert to PIL Image
            img = Image.fromarray(img)
        if self.transform:
            img = self.transform(img)
        return img

train_ds = HFImageDataset(dataset, transform=transform)
dataloader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, drop_last=True)


# -------------------------
# Define a simple DCGAN-like generator & discriminator
# -------------------------
latent_dim = 100

class Generator(nn.Module):
    def __init__(self, latent_dim, img_channels=3, feature_map_size=64):
        super().__init__()
        self.net = nn.Sequential(
            # input: latent vector Z
            nn.ConvTranspose2d(latent_dim, feature_map_size * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(feature_map_size * 8),
            nn.ReLU(True),
            # (fms*8) x 4 x 4

            nn.ConvTranspose2d(feature_map_size * 8, feature_map_size * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size * 4),
            nn.ReLU(True),
            # (fms*4) x 8 x 8

            nn.ConvTranspose2d(feature_map_size * 4, feature_map_size * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size * 2),
            nn.ReLU(True),
            # (fms*2) x 16 x 16

            nn.ConvTranspose2d(feature_map_size * 2, feature_map_size, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size),
            nn.ReLU(True),
            # (fms) x 32 x 32

            nn.ConvTranspose2d(feature_map_size, img_channels, 4, 2, 1, bias=False),
            nn.Tanh()
            # output: img_channels x 64 x 64
        )

    def forward(self, z):
        # z: (batch, latent_dim)
        z = z.view(z.size(0), latent_dim, 1, 1)
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, img_channels=3, feature_map_size=64):
        super().__init__()
        self.net = nn.Sequential(
            # input: img_channels x 64 x 64
            nn.Conv2d(img_channels, feature_map_size, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(feature_map_size, feature_map_size * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(feature_map_size * 2, feature_map_size * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(feature_map_size * 4, feature_map_size * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(feature_map_size * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
            # output: scalar probability
        )

    def forward(self, img):
        return self.net(img).view(-1, 1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gen = Generator(latent_dim).to(device)
disc = Discriminator().to(device)

criterion = nn.BCELoss()
optim_G = torch.optim.Adam(gen.parameters(), lr=0.0002, betas=(0.5, 0.999))
optim_D = torch.optim.Adam(disc.parameters(), lr=0.0002, betas=(0.5, 0.999))


# -------------------------
# Training Loop
# -------------------------
epochs = 20

for epoch in range(epochs):
    for real_imgs in dataloader:
        real_imgs = real_imgs.to(device)
        batch_size = real_imgs.size(0)

        valid = torch.ones(batch_size, 1, device=device)
        fake = torch.zeros(batch_size, 1, device=device)

        # 1. Train Generator
        optim_G.zero_grad()
        z = torch.randn(batch_size, latent_dim, device=device)
        gen_imgs = gen(z)
        g_loss = criterion(disc(gen_imgs), valid)
        g_loss.backward()
        optim_G.step()

        # 2. Train Discriminator
        optim_D.zero_grad()
        real_loss = criterion(disc(real_imgs), valid)
        fake_loss = criterion(disc(gen_imgs.detach()), fake)
        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optim_D.step()

    print(f"[Epoch {epoch+1}/{epochs}] D loss: {d_loss.item():.4f}, G loss: {g_loss.item():.4f}")

    # Optionally: save sample generated images
    if (epoch + 1) % 5 == 0:
        with torch.no_grad():
            sample = gen(torch.randn(16, latent_dim, device=device)).cpu()
            # e.g. save or log sample images...
