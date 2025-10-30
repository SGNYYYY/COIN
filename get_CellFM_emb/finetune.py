import os
import sys
import glob
import time
import math
import datetime
import argparse
import numpy as np
import pandas as pd
import scanpy as sc
import mindspore as ms
import mindspore.numpy as mnp
import mindspore.scipy as msc
import mindspore.dataset as ds
from tqdm import tqdm,trange
from functools import partial
from mindspore import nn,ops
from scipy.sparse import csr_matrix as csm
from mindspore.ops import operations as P
from mindspore.amp import FixedLossScaleManager,all_finite,DynamicLossScaleManager
from mindspore.train import Model, CheckpointConfig, ModelCheckpoint, LossMonitor
from mindspore.context import ParallelMode
from mindspore.communication import init, get_rank, get_group_size
from mindspore.parallel._utils import _get_parallel_mode
from mindspore.common.initializer import initializer, XavierNormal


# sys.path.append('../CellFM')
from config import Config
from finetune_model import *
from utils import Wrapper
from metrics import eval_batch
from utils import eval_scib_metrics
from model import *


parser = argparse.ArgumentParser()
parser.add_argument('--device',type=int,default=0)
parser.add_argument('--data_path',type=str,default="/bigdat2/user/liwb/CellFM/finetune/work1/")
parser.add_argument('--save_path',type=str,default="/bigdat2/user/shanggny/data/TCR_data/Intra/")
parser.add_argument('--check_point_path',type=str,default="/bigdat2/user/shanggny/checkpoint/para80m/6300w_18000_19479-1_38071.ckpt")
parser.add_argument('--data_name',type=str,default='')
parser.add_argument('--ecs',type=float,default=0.8)
parser.add_argument('--mask',type=float,default=0.5)
parser.add_argument('--epoch',type=int,default=30)
parser.add_argument('--batch_size',type=int,default=8)
args = parser.parse_args()


device = args.device
adata_name = args.data_name
path=args.data_path
save_path = args.save_path
check_point_path = args.check_point_path

ecs=args.ecs
mask=args.mask
epochs=args.epoch
batch_size=args.batch_size


# read data
def read_h5ad(path, test_rate=0.1):
    '''
    load dataset and split train and valid
    '''
    # read anndata
    suffix=path.split('.')[-1]
    if suffix=='h5ad':
        adata=sc.read_h5ad(path)
    else:
        adata=sc.read_10x_h5(path)
    # print('origin shape:',adata.shape,len(adata.obs['cell_type'].unique()))
    # gene_info=pd.read_csv(f'../../csv/expand_gene_info.csv',index_col=0,header=0)
    # gene=np.intersect1d(adata.var_names,gene_info.index)
    
    # adata=adata[:,gene]
    # print('after gene intersected shape:',adata.shape)

    data=adata.X.astype(np.float32)
    T=adata.X.sum(1)
    data=csm(np.round(data/np.maximum(1,T/1e5,dtype=np.float32)))
    data.eliminate_zeros()
    adata.X=data


    return adata

class SCrna():
    def __init__(self, adata, filt_len=(200,2048),prep=False):
        min_genes,max_genes=filt_len
        
        self.lable_cls_num=len(adata.obs['cell_type'].unique())

        self.gene_info=pd.read_csv(f'expand_gene_info.csv',index_col=0,header=0)
        self.geneset={j:i+1 for i,j in enumerate(self.gene_info.index)}
        gene=np.intersect1d(adata.var_names,self.gene_info.index)
        print(gene.shape)
        if len(gene)<min_genes:
            raise Exception('common genes not enough')
        
        self.adata=adata[:,gene]
        if prep:
            sc.pp.filter_genes(self.adata,min_cells=1)
            sc.pp.filter_cells(self.adata,min_genes=min_genes)
            sc.pp.filter_cells(self.adata,max_genes=max_genes)
        if len(self.adata)==0:
            raise Exception('samples are filtered')
        print(self.adata.shape)
        print('numbers of genes: ',len(gene))
        self.gene=np.array([self.geneset[i] for i in self.adata.var_names]).astype(np.int32)
        self.T=np.array(self.adata.X.sum(1)).reshape(-1)
        self.data=self.adata.X.astype(np.float32)
    def __len__(self):
        return len(self.adata)
    def __getitem__(self,idx):
        data=np.array(self.data[idx].todense()).reshape(-1)
        T=self.T[idx]
        return data,self.gene,T
    
class TestSCrna():
    def __init__(self, adata, prep=True):
        self.cls=len(adata.obs['cell_type'].unique())

        # load gene info
        self.gene_info=pd.read_csv(f'expand_gene_info.csv',index_col=0,header=0)
        self.geneset={j:i+1 for i,j in enumerate(self.gene_info.index)}

        gene=np.intersect1d(adata.var_names,self.gene_info.index)
        adata=adata[:,gene].copy()

        # label
        adata.obs['cell_type']=adata.obs['cell_type'].astype('category')
        label=adata.obs['cell_type'].cat.codes.values
        adata.obs['label']=label

        # bi
        adata.obs['batch']=adata.obs['batch'].astype('category')
        bi=adata.obs['batch'].cat.codes.values
        adata.obs['bi']=bi

        # data process
        if prep:
            adata.layers['x_normed']=sc.pp.normalize_total(adata,target_sum=1e4,inplace=False)['X']
            adata.layers['x_log1p']=adata.layers['x_normed']
            sc.pp.log1p(adata,layer='x_log1p')
        self.adata=adata
        self.id2label=adata.obs['cell_type'].cat.categories.values
        self.gene=np.array([self.geneset[i] for i in self.adata.var_names]).astype(np.int32)
        self.cls=len(adata.obs['cell_type'].unique())
        self.label=self.adata.obs['label'].values.astype(np.int32)
        self.bi=self.adata.obs['bi'].values.astype(np.int32)
        print(f'adata:',adata.shape,self.cls) 

        if prep:
            self.data=self.adata.layers['x_log1p'].A.astype(np.float32)
        else:
            self.data=self.adata.X.astype(np.int32)

    def __len__(self):
        return len(self.adata)
    
    def __getitem__(self,idx):
        data=self.data[idx].reshape(-1)
        label=self.label[idx]
        bi = self.bi[idx]
        return data,self.gene,label, bi

class Prepare():
    def __init__(
        self,pad_len,pad=2,zero_len=None,
        mask_ratio=0.3,dw=True,
        uw=False,random=False,cut=None
    ):
        self.dw=dw
        self.uw=uw
        self.zero_len=zero_len
        self.n_genes=24078
        self.mask_ratio=mask_ratio
        self.pad_len=pad_len
        self.bern=partial(np.random.binomial,p=0.5)
        self.beta=partial(np.random.beta,a=2,b=2)
        self.bino=np.random.binomial
        self.pad=pad
        self.cut=min(pad_len,(cut or pad_len))
        self.random=random
        self.empty_gene=np.zeros(self.n_genes+1,np.float32)
    def bayes(self,raw_nzdata, T):
        S=T.copy()
        dw_nzdata=raw_nzdata.copy()
        gamma=self.bern(n=1)
        if self.uw:
            T=T*5
        elif gamma==1 and self.dw:
            p=self.beta(size=1)
            dw_nzdata = np.clip(dw_nzdata, 0, None)  # Ensure non-negative values
            dw_nzdata=dw_nzdata.astype(np.int32)
            dw_nzdata=np.maximum(self.bino(dw_nzdata,p.repeat(len(dw_nzdata),0)),1)
            S=dw_nzdata.sum()
        return raw_nzdata,dw_nzdata,S,T
    def normalize(self,data,read):
        data = data.astype(np.float32)
        read = read.astype(np.float32)
        data = np.clip(data, 0, None)  # Ensure non-negative values
        data=np.log1p((data/(read + 1e-8))*1e4).astype(np.float32)
        return data,read
    def zero_idx(self,data):
        seq_len=len(data)
        one=(data!=0).astype(np.float32)
        zero=np.zeros(self.pad_len-seq_len,np.float32)
        zero_mask=np.concatenate([one,zero])
        return data,zero_mask
    def zero_mask(self,seq_len):
        zero_len=self.pad_len-seq_len
        unmasked=np.ones(zero_len,np.float32)
        pad=np.zeros(zero_len,np.float32)
        pad=np.stack([unmasked,pad],1)
        l=int(self.mask_ratio*min(seq_len,zero_len))
        mask=np.random.choice(np.arange(zero_len),l,replace=False)
        zero_mask=np.zeros(zero_len,np.float32)
        if not self.random:
            zero_mask[mask[:int(0.8*l)]]=1
        else:
            zero_mask[mask]=1
        pad[mask]=0
        return pad,zero_mask
    def mask(self,dw_nzdata):
        seq_len=len(dw_nzdata)
        l=int(self.mask_ratio*seq_len)
        mask=np.arange(seq_len)
        unmasked=np.ones_like(dw_nzdata)
        dw_nzdata=np.stack([unmasked,dw_nzdata],1)
        if l>0:
            mask=np.random.permutation(seq_len)[:l]
            if not self.random:
                dw_nzdata[mask[:int(0.8*l)]]=0
            else: 
                dw_nzdata[mask]=0
        mask_gene=np.zeros(seq_len,np.float32)
        mask_gene[mask]=1
        return dw_nzdata,mask_gene
    def pad_gene(self,data,z_data):
        return np.concatenate((data,z_data))
    def pad_zero(self,data):
        shape=(self.pad_len-data.shape[0],*data.shape[1:])
        pad=np.zeros(shape,data.dtype)
        data=np.concatenate((data,pad),0)
        return data
    def seperate(self,raw_data):
        nonz=raw_data.nonzero()[0]
        zero=np.where(raw_data==0)[0]
        return raw_data,nonz,zero
    def compress(self,data,idx):
        return data,data[idx],idx
    def sample(self,data,nonz,zero,freq=None):
        cutted=np.array([])
        if len(nonz)>self.cut:
            w=np.log1p(data[nonz])
            w=w/w.sum()
            order=np.random.choice(np.arange(len(nonz)),len(nonz),replace=False,p=w)
            order=nonz[order]
            nonz=np.sort(order[:self.cut])
            cutted=np.sort(order[self.cut:])
        w=None
        l=self.zero_len or (self.pad_len-len(nonz))
        l = min(l, len(zero))  # Ensure l is not larger than the population
        if len(zero) == 0:
            z_sample = np.array([])  # Return an empty array
        else:
            if freq is not None:
                w=freq[zero]
                ttl=w.sum()
                if ttl>0:
                    w=w/ttl
                else:
                    w = None  # Set w to None if ttl is zero
                if w is not None and np.isnan(w).any():
                    w = None  # Set w to None if w contains NaN values
            z_sample=np.random.choice(zero,l,replace=False,p=w)
        seq_len=len(nonz)
        return data,nonz,cutted,z_sample,seq_len
    def cat_st(self,S,T):
        ST_feat=np.log1p(np.array([S,T]).astype(np.float32)/1000)
        return ST_feat
    def attn_mask(self,seq_len):
        mask_row=np.zeros(self.pad_len+self.pad)
        mask_row[:seq_len+self.pad]=1
        return mask_row.astype(np.float32)
    
def build_dataset(
    data,prep,batch,
    pad_zero=True,
    drop=True,
    label=False,
    shuffle=False,
    rank_size=None,
    rank_id=None,
):
    dataset = ds.GeneratorDataset(
        data, 
        column_names=['data','gene','T']+(['label'] if label else []),
        shuffle=shuffle,
        num_shards=rank_size, 
        shard_id=rank_id
    )
    dataset = dataset.map(
        prep.seperate, input_columns=['data'],
        output_columns=['data', 'nonz','zero']
    )
    dataset = dataset.map(
        prep.sample, input_columns=['data','nonz','zero'],
        output_columns=['data','nonz','cuted','z_sample','seq_len']
    )
    dataset = dataset.map(
        prep.compress, input_columns=['data','nonz'],
        output_columns=['raw_data','raw_nzdata', 'nonz']
    )
    dataset = dataset.map(
        prep.compress, input_columns=['gene','nonz'],
        output_columns=['gene','nonz_gene', 'nonz']
    )
    if not pad_zero:
        dataset = dataset.map(
            prep.compress, input_columns=['gene','z_sample'],
            output_columns=['gene','z_gene', 'z_sample']
        )
    dataset = dataset.map(
        prep.bayes, input_columns=['raw_nzdata', 'T'],
        output_columns=['raw_nzdata', 'dw_nzdata', 'S', 'T']
    )
    dataset = dataset.map(
        prep.normalize, input_columns=['dw_nzdata','S'],
    )
    dataset = dataset.map(
        prep.normalize, input_columns=['raw_nzdata','T'],
    )
    dataset = dataset.map(
        prep.cat_st, input_columns=['S','T'], output_columns=['ST_feat']
    )
    if pad_zero:
        dataset = dataset.map(
            prep.attn_mask, input_columns=['seq_len'],
            output_columns=['zero_idx']
        )
        dataset = dataset.map(
            prep.mask, input_columns=['dw_nzdata'],
            output_columns=['dw_nzdata', 'mask_gene']
        )
        dataset = dataset.map(prep.pad_zero, input_columns=['raw_nzdata'])
        dataset = dataset.map(prep.pad_zero, input_columns=['dw_nzdata'])
        dataset = dataset.map(prep.pad_zero, input_columns=['nonz_gene'])
        dataset = dataset.map(prep.pad_zero, input_columns=['mask_gene'])
    else:
        dataset = dataset.map(
            prep.zero_idx, input_columns=['dw_nzdata'],
            output_columns=['dw_nzdata','zero_idx']
        )
        dataset = dataset.map(
            prep.mask, input_columns=['dw_nzdata'],
            output_columns=['dw_nzdata', 'mask_gene']
        )
        dataset = dataset.map(
            prep.zero_mask, input_columns=['seq_len'],
            output_columns=['zero_pad', 'zero_mask']
        )
        dataset = dataset.map(
            prep.pad_gene, output_columns=['nonz_gene'],
            input_columns=['nonz_gene','z_gene'],
        )
        dataset = dataset.map(prep.pad_zero, input_columns=['raw_nzdata'])
        
        dataset = dataset.map(
            prep.pad_gene, output_columns=['dw_nzdata'],
            input_columns=['dw_nzdata','zero_pad'],
        )
        dataset = dataset.map(
            prep.pad_gene, output_columns=['mask_gene'],
            input_columns=['mask_gene','zero_mask'],
        )
    dataset=dataset.project(
        columns=[
            'raw_nzdata','dw_nzdata','ST_feat',
            'nonz_gene','mask_gene','zero_idx'
        ]+(['label'] if label else [])
    )
    dataset = dataset.batch(
        batch,
        num_parallel_workers=1, 
        drop_remainder=drop, 
    )
    return dataset

def build_testdata(
    data, prep, batch,
    rank_size=None,
    rank_id=None,
    drop=True,
    shuffle=True
):
    dataset = ds.GeneratorDataset(
        data, 
        column_names=['data','gene','label',"bi"],
        shuffle=shuffle,
        num_shards=rank_size, 
        shard_id=rank_id
    )
    dataset = dataset.map(
        prep.seperate, input_columns=['data'],
        output_columns=['data', 'nonz','zero']
    )
    dataset = dataset.map(
        prep.sample, input_columns=['data','nonz','zero'],
        output_columns=['data','nonz','cuted','z_sample','seq_len']
    )
    dataset = dataset.map(
        prep.compress, input_columns=['data','nonz'],
        output_columns=['data','nonz_data', 'nonz']
    )
    dataset = dataset.map(
        prep.compress, input_columns=['gene','nonz'],
        output_columns=['gene','nonz_gene', 'nonz']
    )
    dataset = dataset.map(
        prep.attn_mask, input_columns=['seq_len'],
        output_columns=['zero_idx']
    )
    dataset = dataset.map(prep.pad_zero, input_columns=['nonz_data'])
    dataset = dataset.map(prep.pad_zero, input_columns=['nonz_gene'])
    dataset=dataset.project(
        columns=['nonz_data','nonz_gene','zero_idx','label',"bi"]
    )
    dataset = dataset.batch(
        batch,
        num_parallel_workers=4, 
        drop_remainder=drop, 
    )
    return dataset

def get_embed(adata, dataset, data_path, checkpoint_path, save_result_dir):


    # make cfg
    cfg=Config()
    cfg.num_cls=dataset.cls
    cfg.enc_nlayers=2

    # data process
    prep=Prepare(cfg.nonz_len,pad=1,mask_ratio=0,random=False)
    data_loader=build_testdata(dataset, prep, 16, drop=False, shuffle=False)

    # load pretrained weight
    para=ms.load_checkpoint(checkpoint_path)
    backbone=Backbone(len(dataset.geneset), cfg)
    ms.load_param_into_net(backbone, para)

    # get embedding
    embeddings = np.memmap(
        filename= save_result_dir + data_path + '.dat',
        dtype = 'float32',
        mode = 'w+',
        shape = (adata.shape[0], cfg.enc_dims)
    )
    labels = np.memmap(
        filename= save_result_dir + data_path + '_label' + '.dat',
        dtype = 'int',
        mode = 'w+',
        shape = (adata.shape[0],)
    )
    bis = np.memmap(
        filename= save_result_dir + data_path + '_bi' + '.dat',
        dtype = 'int',
        mode = 'w+',
        shape = (adata.shape[0],)
    )
    idx = 0

    for expr,gene,zero_idx,label, bi in tqdm(data_loader):
        embedding = backbone(expr,gene,zero_idx).asnumpy()
        embeddings[idx:idx+embedding.shape[0], :] = embedding[:, 0, :]
        labels[idx:idx+label.shape[0]] = label
        bis[idx:idx+bi.shape[0]] = bi
        embeddings.flush()
        labels.flush()
        bis.flush()
        idx += embedding.shape[0]


def evaluate(adata, data_path, save_result_dir, cfg, id2label):
    
    embedding = np.memmap(
        filename = save_result_dir + data_path + '.dat', 
        dtype = 'float32', 
        mode = 'r', 
        shape = (adata.shape[0], cfg.enc_dims)
    )
    cls_embedding = np.array(embedding)
    print(cls_embedding.shape)

    label = np.memmap(
        filename = save_result_dir + data_path + '_label.dat', 
        dtype = 'int', 
        mode = 'r', 
        shape = (adata.shape[0], )
    )
    print(label.shape)

    bi = np.memmap(
        filename = save_result_dir + data_path + '_bi.dat', 
        dtype = 'int', 
        mode = 'r', 
        shape = (adata.shape[0], )
    )
    print(bi.shape)
    palette = ["#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#bcbd22",
    "#17becf",
    ]
    adata_cls_embedding = sc.AnnData(cls_embedding)
    adata_cls_embedding.obs['label'] = [str(item) for item in list(label)]
    adata_cls_embedding.obs['cell_type'] = [str(id2label[item]) for item in list(label)]
    adata_cls_embedding.obs["label"] = adata_cls_embedding.obs["label"].astype('category')
    adata_cls_embedding.obs["cell_type"] = adata_cls_embedding.obs["cell_type"].astype('category')
    adata_cls_embedding.obs["bi"] = [str(item) for item in list(bi)]
    adata_cls_embedding.obs["bi"] = adata_cls_embedding.obs["bi"].astype('category')
    print(adata_cls_embedding)

    adata_cls_embedding.obsm["X_umap"] = adata_cls_embedding.X
    metric = eval_scib_metrics(adata_cls_embedding, batch_key="bi", label_key="label", embed_key="X_umap")
    
    sc.pp.neighbors(adata_cls_embedding, use_rep="X", n_neighbors=10, n_pcs=40)
    sc.tl.umap(adata_cls_embedding, min_dist=0.3)
    fig = sc.pl.umap(adata_cls_embedding, color=['cell_type'], title=("Cell type, AvgBIO: %.4f") % metric["avg_bio"], palette = palette, frameon=False, return_fig=True, show=True)
    fig.savefig(save_result_dir+data_path+"_label.png", dpi=300)
    fig = sc.pl.umap(adata_cls_embedding, color=['bi'], title=("Batch, AvgBIO: %.4f") % metric["avg_bio"], palette = palette, frameon=False, return_fig=True, show=True)
    fig.savefig(save_result_dir+data_path+"_bi.png", dpi=300)

    return metric

device_id = device
adata_path = path+adata_name


save_checkpoint_path = save_path + f"checkpoint_" + adata_name.split(".")[0]
checkpoint_name = adata_name.split(".")[0]

mask_ratio=mask

ms.set_context(
    device_target='GPU', 
    mode=ms.GRAPH_MODE,
    device_id=device_id,
)
ms.set_seed(0)
cfg=Config()
cfg.ecs_threshold=ecs
cfg.add_zero=True
cfg.pad_zero=True
cfg.ecs=True
cfg.enc_nlayers=2

print("Reading data")
adata = read_h5ad(adata_path)
if "batch" not in adata.obs.columns:
    print("Warning: 'batch' column not found in adata.obs")
if "cell_type" not in adata.obs.columns:
    print("Warning: 'cell_type' column not found in adata.obs")
    adata.obs["cell_type"] = [None]*adata.X.shape[0]
trainset=SCrna(adata)

prep=Prepare(cfg.nonz_len,pad=1,mask_ratio=mask_ratio,random=False)
train_loader=build_dataset(trainset, prep, batch_size ,pad_zero=cfg.pad_zero, drop=True, shuffle=True)

para=ms.load_checkpoint(check_point_path)
model = FinetuneModel(len(trainset.geneset),cfg)
ms.load_param_into_net(model, para)
optimizer=nn.Adam(model.trainable_params(),learning_rate=1e-7,weight_decay=1e-5)
update_cell=nn.DynamicLossScaleUpdateCell(1,2,1000)
wrapper=Wrapper(model,optimizer)
trainer=Model(
    wrapper,
    eval_network=model,
    amp_level='O0',
    metrics={
        'val loss':eval_batch(),
    },
)
steps_per_epoch = train_loader.get_dataset_size()
loss_cb = LossMonitor(steps_per_epoch)
ckpt_config = CheckpointConfig(
    save_checkpoint_steps=len(train_loader),
    keep_checkpoint_max=1000,
    integrated_save=False,
    async_save=False
)
ckpt_cb = ModelCheckpoint(
    prefix=checkpoint_name, 
    directory=save_checkpoint_path, 
    config=ckpt_config
)
cbs=[loss_cb,ckpt_cb]

print("start finetuning")
trainer.train(epochs,train_loader,callbacks=cbs)
