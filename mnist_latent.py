import numpy as np
import torch
from torch import nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from pathlib import Path

OUT=Path('latent_results'); OUT.mkdir(exist_ok=True)
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
EPOCHS=25
BETAS=[0,0.1,1,5,10]
train=datasets.MNIST('data',train=True,download=True,transform=transforms.ToTensor())
test=datasets.MNIST('data',train=False,download=True,transform=transforms.ToTensor())
Xtrain=train.data.numpy().reshape(-1,784).astype('float32')/255
Xtest=test.data.numpy().reshape(-1,784).astype('float32')/255
y=test.targets.numpy()
class Model(nn.Module):
    def __init__(self, variational):
        super().__init__(); self.variational=variational
        self.encoder=nn.Sequential(nn.Linear(784,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,4 if variational else 2))
        self.decoder=nn.Sequential(nn.Linear(2,128),nn.ReLU(),nn.Linear(128,256),nn.ReLU(),nn.Linear(256,784),nn.Sigmoid())
    def encode(self,x):
        h=self.encoder(x)
        if not self.variational: return h,None
        mu,logvar=h.chunk(2,dim=-1)
        return mu,logvar.clamp(-16,10)
    def forward(self,x):
        mu,lv=self.encode(x)
        z=mu if lv is None else mu+torch.exp(lv/2)*torch.randn_like(mu)
        return self.decoder(z),mu,lv,z

def fit(variational,beta):
    torch.manual_seed(42)
    model=Model(variational).to(DEVICE)
    loader=DataLoader(train,batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(42))
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    for epoch in range(EPOCHS):
        model.train(); sums=np.zeros(2)
        for x,_ in loader:
            x=x.flatten(1).to(DEVICE); rec,mu,lv,z=model(x)
            r=(rec-x).square().sum(1).mean()
            kl=torch.zeros((),device=DEVICE) if lv is None else .5*(mu.square()+lv.exp()-1-lv).sum(1).mean()
            opt.zero_grad(); (r+beta*kl).backward(); opt.step()
            sums+=np.array([r.item(),kl.item()])*len(x)
        print(f'VAE={variational} beta={beta} epoch={epoch+1}: reconstruction, KL = {sums/len(train)}')
    return model.eval()

@torch.no_grad()
def evaluate(model):
    mus=[]; samples=[]; variances=[]; errors=[]; kls=[]
    for x in torch.from_numpy(Xtest).split(512):
        x=x.to(DEVICE); rec,mu,lv,z=model(x)
        mus.append(mu.cpu().numpy()); samples.append(z.cpu().numpy())
        if lv is not None:
            variances.append(lv.exp().cpu().numpy()); kls.extend((.5*(mu.square()+lv.exp()-1-lv).sum(1)).cpu().numpy())
        errors.extend((rec-x).square().sum(1).cpu().numpy())
    return np.concatenate(mus),np.concatenate(samples),np.mean(variances) if variances else np.nan,np.mean(errors),np.mean(kls) if kls else np.nan

pca=PCA(n_components=2,random_state=42).fit(Xtrain)
models={'AE':fit(False,0)}
for beta in BETAS: models[f'VAE beta={beta}']=fit(True,beta)
coords=pca.transform(Xtest)
results={'PCA':(coords,coords,np.nan,np.mean(np.sum((Xtest-pca.inverse_transform(coords))**2,axis=1)),np.nan)}
for name,model in models.items():
    results[name]=evaluate(model)
    torch.save(model.state_dict(),OUT/(name.replace(' ','_')+'.pt'))

def scatter(names,index,filename,fixed=False):
    fig,axes=plt.subplots(1,len(names),figsize=(4*len(names),4),squeeze=False)
    for ax,name in zip(axes[0],names):
        z=results[name][index]
        sc=ax.scatter(z[:,0],z[:,1],c=y,cmap='tab10',vmin=-.5,vmax=9.5,s=2,alpha=.5,rasterized=True)
        ax.set(title=name,xlabel='$z_1$',ylabel='$z_2$',aspect='equal')
        if fixed: ax.set(xlim=(-4,4),ylim=(-4,4))
    fig.colorbar(sc,ax=list(axes[0]),ticks=range(10),shrink=.7,label='Digit')
    fig.savefig(OUT/filename,dpi=220,bbox_inches='tight'); plt.close(fig)
scatter(['PCA','AE','VAE beta=0','VAE beta=1'],0,'comparison_means.png')
scatter([f'VAE beta={b}' for b in BETAS],1,'beta_samples.png')
scatter([f'VAE beta={b}' for b in BETAS],1,'beta_samples_fixed_axes.png',True)

@torch.no_grad()
def manifold(name,decode,limits):
    n=15; axis=np.linspace(*limits,n); xx,yy=np.meshgrid(axis,axis[::-1]); z=np.stack([xx.ravel(),yy.ravel()],1).astype('float32')
    imgs=np.clip(decode(z),0,1).reshape(n,n,28,28).transpose(0,2,1,3).reshape(n*28,n*28)
    fig,ax=plt.subplots(figsize=(7,7)); ax.imshow(imgs,cmap='gray',extent=[*limits,*limits]); ax.set(title=name,xlabel='$z_1$',ylabel='$z_2$'); fig.savefig(OUT/(name.replace(' ','_')+'_grid.png'),dpi=180,bbox_inches='tight'); plt.close(fig)
for name in results:
    z=results[name][0]; lo,hi=np.quantile(z,[.01,.99]); limits=(float(lo),float(hi)) if name in ('PCA','AE','VAE beta=0') else (-3.,3.)
    decode=pca.inverse_transform if name=='PCA' else lambda z,m=models[name]:m.decoder(torch.from_numpy(z).to(DEVICE)).cpu().numpy()
    manifold(name,decode,limits)
    print(name,'test SSE, KL, mean variance:',results[name][3],results[name][4],results[name][2])
