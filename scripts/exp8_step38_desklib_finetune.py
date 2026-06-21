#!/usr/bin/env python3
"""
实验8 第三点八阶段：Desklib 监督微调实验
===========================================
在实验8数据上微调 desklib/ai-text-detector-v1.01，比较输入策略。
"""

import json, os as _os, re, sys, time, copy
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; import matplotlib.font_manager as fm; import matplotlib.ticker as mticker
import numpy as np; import pandas as pd
import torch; import torch.nn as nn; import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ---------------------------------------------------------------------------
RANDOM_STATE = 42; BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "ai_generated_train.parquet"
OUTPUT_DIR = BASE_DIR / "outputs" / "exp8_step38_desklib_finetune"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for _k in ['https_proxy','http_proxy','all_proxy','ALL_PROXY','HTTPS_PROXY','HTTP_PROXY']: _os.environ.pop(_k, None)
_os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
torch.manual_seed(RANDOM_STATE); np.random.seed(RANDOM_STATE)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(RANDOM_STATE)
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(f"[device] {DEVICE}  [bf16] {USE_BF16}  [gpu] {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

# ---------------------------------------------------------------------------
def setup_font():
    chosen = None
    for fp, key in [
        (str(Path.home() / ".fonts" / "msyh.ttc"), "Microsoft YaHei"),
        (str(Path.home() / ".fonts" / "msyhbd.ttc"), "Microsoft YaHei"),
        ("/usr/share/fonts/truetype/arphic/uming.ttc", "UMing CN"),
        ("/usr/share/fonts/truetype/arphic/ukai.ttc", "UKai CN"),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "CJK SC"),
    ]:
        try:
            fm.fontManager.addfont(fp)
            for f in fm.fontManager.ttflist:
                if key in f.name:
                    chosen = f.name
                    break
            if chosen:
                break
        except Exception:
            continue
    if chosen:
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        print(f"[font] {chosen}")
    return chosen

def sty(ax,t,xl,yl):
    ax.set_title(t,fontsize=14,fontweight="bold",pad=12); ax.set_xlabel(xl,fontsize=12,labelpad=8); ax.set_ylabel(yl,fontsize=12,labelpad=8)
    ax.tick_params(labelsize=9); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8); ax.spines["bottom"].set_linewidth(0.8); ax.grid(alpha=0.25,linestyle="--",linewidth=0.5)

# ---------------------------------------------------------------------------
# Model loading (same as Step 3.7)
# ---------------------------------------------------------------------------
def load_model():
    from transformers import AutoTokenizer, AutoConfig, DebertaV2Model
    from safetensors.torch import load_file; import glob
    mid="desklib/ai-text-detector-v1.01"
    cache_dir=Path.home()/".cache"/"huggingface"/"hub"
    snapshots=list(cache_dir.glob(f"models--{mid.replace('/','--')}/snapshots/*"))
    if not snapshots: return None,None,"no snapshot"
    ckpt=snapshots[0]/"model.safetensors"
    if not ckpt.exists(): return None,None,"no ckpt"
    tok=AutoTokenizer.from_pretrained(mid,trust_remote_code=True)
    cfg=AutoConfig.from_pretrained(mid,trust_remote_code=True)
    state=load_file(str(ckpt))
    # remap model.encoder.* → encoder.*
    remapped={}; cls_w=cls_b=None
    for k,v in state.items():
        if k=="classifier.weight": cls_w=v
        elif k=="classifier.bias": cls_b=v
        elif k.startswith("model."): remapped[k[len("model."):]]=v
        else: remapped[k]=v
    base=DebertaV2Model(cfg)
    missing,unexpected=base.load_state_dict(remapped,strict=False)
    print(f"  encoder: missing={len(missing)} unexpected={len(unexpected)}")

    class Model(nn.Module):
        def __init__(self): super().__init__(); self.enc=base; self.cls=nn.Linear(1024,1)
        def forward(self,input_ids,attention_mask,**kw):
            out=self.enc(input_ids=input_ids,attention_mask=attention_mask)
            m=attention_mask.unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            pooled=(out.last_hidden_state*m).sum(dim=1)/m.sum(dim=1).clamp(min=1e-9)
            return self.cls(pooled)
    m=Model(); m.cls.weight.data=cls_w.clone(); m.cls.bias.data=cls_b.clone(); m.eval()
    return m.to(DEVICE),tok,None

# ---------------------------------------------------------------------------
# Tokenizers for different strategies
# ---------------------------------------------------------------------------
def encode_head512(texts,tok):
    enc=tok(list(texts),truncation=True,max_length=512,padding="max_length",return_tensors="pt")
    return enc["input_ids"],enc["attention_mask"]

def encode_headtail512(texts,tok):
    """Head + tail: ~255 tokens each, total ≤ 512."""
    ids_list,masks_list=[],[]
    for t in texts:
        ids=tok.encode(t,truncation=False,add_special_tokens=True)
        if len(ids)>2:
            body=ids[1:-1]; half=min(255,len(body)//2)
            head=body[:half]; tail=body[-half:] if len(body)>half else []
            new_ids=[ids[0]]+list(head)+list(tail)
            if ids[-1]!=ids[0]: new_ids.append(ids[-1])
            ids_t=torch.tensor(new_ids[:512],dtype=torch.long)
        else: ids_t=torch.tensor(ids[:512],dtype=torch.long)
        if len(ids_t)<512: ids_t=torch.cat([ids_t,torch.zeros(512-len(ids_t),dtype=torch.long)])
        mask=(ids_t!=0).long()
        ids_list.append(ids_t); masks_list.append(mask)
    return torch.stack(ids_list),torch.stack(masks_list)

def chunk_document(text,tok,max_len=512,stride=256,max_chunks=12):
    """Split document into overlapping chunks. Returns list of (input_ids, attention_mask)."""
    ids=tok.encode(text,truncation=False,add_special_tokens=True)
    body=ids[1:-1] if len(ids)>2 else ids
    chunk_size=max_len-2; chunks=[]
    for start in range(0,max(1,len(body)),stride):
        c_body=body[start:start+chunk_size]
        # Let's fix: use proper token wrapping
        c_ids=[ids[0]]+list(c_body)
        if ids[-1]!=ids[0]: c_ids.append(ids[-1])
        c_ids=c_ids[:max_len]
        c_t=torch.zeros(max_len,dtype=torch.long)
        c_t[:len(c_ids)]=torch.tensor(c_ids,dtype=torch.long)
        mask=(c_t!=0).long()
        chunks.append((c_t,mask))
        if len(chunks)>=max_chunks: break
    return chunks

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
class BaseDataset(Dataset):
    def __init__(self,texts,labels,encode_fn): self.texts=list(texts); self.labels=list(labels); self.encode=encode_fn
    def __len__(self): return len(self.texts)
    def __getitem__(self,i):
        ids,mask=self.encode([self.texts[i]])
        return ids[0],mask[0],torch.tensor(self.labels[i],dtype=torch.float)

class ChunkTrainDataset(Dataset):
    def __init__(self,texts,labels,tok,max_len=512,stride=256,max_chunks=6):
        self.samples=[]
        for txt,lab in zip(texts,labels):
            chunks=chunk_document(txt,tok,max_len,stride,max_chunks)
            for ids,mask in chunks: self.samples.append((ids,mask,float(lab)))
    def __len__(self): return len(self.samples)
    def __getitem__(self,i):
        ids,mask,lab=self.samples[i]
        return ids,mask,torch.tensor(lab,dtype=torch.float)

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def compute_metrics(y_true,y_pred):
    return (accuracy_score(y_true,y_pred),
            precision_score(y_true,y_pred,average="binary",pos_label=1,zero_division=0),
            recall_score(y_true,y_pred,average="binary",pos_label=1,zero_division=0),
            f1_score(y_true,y_pred,average="binary",pos_label=1,zero_division=0),
            confusion_matrix(y_true,y_pred,labels=[0,1]))

def evaluate(model,loader):
    model.eval(); all_probs,all_labels=[],[]
    with torch.no_grad():
        for ids,mask,lab in loader:
            ids,mask=ids.to(DEVICE),mask.to(DEVICE)
            logits=model(ids,attention_mask=mask)
            all_probs.extend(torch.sigmoid(logits).cpu().numpy().flatten().tolist())
            all_labels.extend(lab.tolist())
    return np.array(all_probs),np.array(all_labels)

def evaluate_chunk(model,chunked_data,aggregation="mean"):
    """Document-level evaluation for chunked data. chunked_data: list of (list_of_chunks, label)."""
    model.eval(); doc_probs,doc_labels=[],[]
    with torch.no_grad():
        for chunks,label in chunked_data:
            probs=[]
            for ids,mask in chunks:
                ids,mask=ids.unsqueeze(0).to(DEVICE),mask.unsqueeze(0).to(DEVICE)
                logits=model(ids,attention_mask=mask)
                probs.append(torch.sigmoid(logits).item())
            if not probs: probs=[0.5]
            p=np.array(probs)
            if aggregation=="mean": dp=p.mean()
            elif aggregation=="max": dp=p.max()
            elif aggregation=="top2-mean": dp=np.sort(p)[-2:].mean() if len(p)>=2 else p.mean()
            else: dp=p.mean()
            doc_probs.append(dp); doc_labels.append(label)
    return np.array(doc_probs),np.array(doc_labels)

def search_threshold(probs,labels):
    best_th,best_acc,best_f1=0.5,0.0,0.0
    for th in np.arange(0.50,0.995,0.01):
        preds=(probs>=th).astype(int); acc=accuracy_score(labels,preds); f1=f1_score(labels,preds,average="binary",pos_label=1,zero_division=0)
        if acc>best_acc or (acc==best_acc and f1>best_f1): best_acc,best_f1,best_th=acc,f1,th
    for th in [0.995,0.999]:  # extra
        preds=(probs>=th).astype(int); acc=accuracy_score(labels,preds); f1=f1_score(labels,preds,average="binary",pos_label=1,zero_division=0)
        if acc>best_acc or (acc==best_acc and f1>best_f1): best_acc,best_f1,best_th=acc,f1,th
    return best_th,best_acc,best_f1

def train_one_epoch(model,loader,optimizer,scheduler=None):
    model.train(); total_loss=0.0; criterion=nn.BCEWithLogitsLoss()
    for ids,mask,lab in loader:
        ids,mask,lab=ids.to(DEVICE),mask.to(DEVICE),lab.to(DEVICE)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=USE_BF16):
            logits=model(ids,attention_mask=mask).squeeze(-1); loss=criterion(logits,lab)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
        if scheduler: scheduler.step()
        total_loss+=loss.item()*ids.size(0)
    return total_loss/len(loader.dataset)

def finetune_config(cfg_name,model,train_loader,val_fn,val_labels,epochs=3,lr=1e-5,batch_size=16):
    """Fine-tune and return best result. val_fn: callable that returns (probs, labels)."""
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.01)
    num_steps=epochs*len(train_loader)
    warmup_steps=max(1,int(num_steps*0.06))
    # Linear warmup scheduler
    def lr_lambda(step):
        if step<warmup_steps: return step/max(1,warmup_steps)
        return max(0.0,1.0-(step-warmup_steps)/(num_steps-warmup_steps))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda)
    history=[]; best_acc,best_state=0.0,None; t0=time.time()

    for ep in range(1,epochs+1):
        t_ep=time.time()
        train_loss=train_one_epoch(model,train_loader,opt,sched)
        probs,labels=val_fn()
        th,acc,f1=search_threshold(probs,labels)
        preds=(probs>=0.5).astype(int); acc_def=accuracy_score(labels,preds)
        prec=precision_score(labels,(probs>=th).astype(int),average="binary",pos_label=1,zero_division=0)
        rec=recall_score(labels,(probs>=th).astype(int),average="binary",pos_label=1,zero_division=0)
        val_loss=float(F.binary_cross_entropy(torch.tensor(probs,dtype=torch.float32),torch.tensor(labels,dtype=torch.float32)))

        history.append({"epoch":ep,"train_loss":train_loss,"val_loss":val_loss,
                        "val_acc_def":acc_def,"val_acc_best":acc,"val_f1":f1,"val_prec":prec,"val_rec":rec,
                        "best_threshold":th,"epoch_time":time.time()-t_ep})
        print(f"    ep{ep}: loss={train_loss:.4f} val_acc_def={acc_def:.4f} val_acc_best={acc:.4f}(th={th:.2f}) f1={f1:.4f}")

        if acc>best_acc:
            best_acc=acc; best_state=copy.deepcopy(model.state_dict()); best_f1=f1; best_th=th
            print(f"      ← best (acc={acc:.4f})")
    total_time=time.time()-t0
    print(f"  完成: best_acc={best_acc:.4f} th={best_th:.2f} time={total_time:.1f}s")
    return {"best_acc":best_acc,"best_th":best_th,"best_f1":best_f1,"best_prec":precision_score(labels,(probs>=best_th).astype(int),average="binary",pos_label=1,zero_division=0),
            "best_rec":recall_score(labels,(probs>=best_th).astype(int),average="binary",pos_label=1,zero_division=0),
            "history":history,"best_state":best_state,"total_time":total_time,"val_loss":val_loss}

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_bar_comparison(rows,title,ylabel,save_path,cmap_name,metric_key):
    rows_s=sorted(rows,key=lambda x:x[metric_key],reverse=True)
    labels=[r["label"] for r in rows_s]; vals=[r[metric_key] for r in rows_s]
    fig,ax=plt.subplots(figsize=(13,6.5)); n=len(vals); x=np.arange(n)
    colors=plt.get_cmap(cmap_name)(np.linspace(0.35,0.90,n+1))[1:]
    bars=ax.bar(x,vals,width=0.5,color=colors,edgecolor="#555",linewidth=0.6)
    for bar,val in zip(bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.002,f"{val:.4f}",ha="center",va="bottom",fontsize=8.5,fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels,rotation=20,ha="right",fontsize=8)
    ax.set_ylim(min(vals)-0.02,min(max(vals)+0.015,1.005))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    sty(ax,title,"模型配置",ylabel)
    fig.tight_layout(pad=1.5); fig.savefig(save_path,dpi=300,bbox_inches="tight",facecolor="white"); plt.close(fig)

def plot_cm(cm,title,save_path):
    fig,ax=plt.subplots(figsize=(6.5,5.5)); im=ax.imshow(cm,interpolation="nearest",cmap=plt.cm.Blues,aspect="auto")
    cbar=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.04); cbar.set_label("样本数量",fontsize=12,labelpad=8); cbar.ax.tick_params(labelsize=10)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["人工撰写（0）","AI生成（1）"],yticklabels=["人工撰写（0）","AI生成（1）"])
    thresh=cm.max()/2.0
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>thresh else "#222",fontsize=18,fontweight="bold")
    sty(ax,title,"预测标签","真实标签")
    fig.tight_layout(pad=1.5); fig.savefig(save_path,dpi=300,bbox_inches="tight",facecolor="white"); plt.close(fig)

def plot_threshold(ths,accs,best_th,save_path):
    fig,ax=plt.subplots(figsize=(8,5)); ax.plot(ths,accs,"o-",color="#3182bd",lw=1.5,ms=4)
    ax.axvline(x=best_th,color="#e6550d",linestyle="--",lw=1.5,label=f"最优阈值={best_th:.2f}"); ax.legend(fontsize=10)
    ax.set_xlim(0.48,1.0); ax.set_ylim(min(accs)-0.01,max(accs)+0.01)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    sty(ax,"Desklib微调阈值搜索结果","AI概率阈值","准确率")
    fig.tight_layout(pad=1.5); fig.savefig(save_path,dpi=300,bbox_inches="tight",facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------------------
def main():
    print("="*60); print("实验8 第三点八阶段：Desklib 微调实验"); print("="*60)
    setup_font()

    # Load data
    print("\n[1] 数据")
    df=pd.read_parquet(TRAIN_PATH)
    texts=df[df.columns[0]].astype(str).fillna("").str.strip().to_numpy(dtype=str,na_value="")
    labels=df[df.columns[1]].astype(float).astype(int).to_numpy(dtype=int)
    X_tr,X_val,y_tr,y_val=train_test_split(texts,labels,test_size=0.2,random_state=RANDOM_STATE,stratify=labels)
    print(f"  Train: {len(X_tr)}  Val: {len(X_val)}")
    print(f"  Val labels: 0={sum(y_val==0)} 1={sum(y_val==1)}")

    # Load model
    print("\n[2] 加载模型"); model,tok,err=load_model()
    if model is None: print(f"  FAIL: {err}"); return
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")

    # Direct inference (reproduce Step 3.7) — batched to save memory
    print("\n[3] 直接迁移验证 (复现 Step 3.7)")
    t0=time.time()
    probs_direct=[]
    for i in range(0,len(X_val),64):
        batch_texts=list(X_val[i:i+64])
        ids,mask=encode_head512(batch_texts,tok); ids,mask=ids.to(DEVICE),mask.to(DEVICE)
        with torch.no_grad():
            p=torch.sigmoid(model(ids,attention_mask=mask)).cpu().numpy().flatten()
        probs_direct.append(p)
    probs_direct=np.concatenate(probs_direct)
    th_d,acc_d,f1_d=search_threshold(probs_direct,y_val)
    print(f"  Direct: th={th_d:.2f} acc={acc_d:.4f} f1={f1_d:.4f} time={time.time()-t0:.1f}s")

    all_metrics=[]; all_history=[]; best_overall_acc=acc_d; best_overall=None

    BATCH_TRAIN = 8   # 保守，避免 OOM
    BATCH_EVAL = 32

    # ---- Config A: head-512, lr=1e-5 ----
    print("\n[4] 配置A: head-512, lr=1e-5, epochs=3")
    m_a=copy.deepcopy(model); m_a.train()
    ds_a=BaseDataset(X_tr,y_tr,lambda txts: encode_head512(txts,tok))
    loader_a=DataLoader(ds_a,batch_size=BATCH_TRAIN,shuffle=True)
    def val_fn_a(): return evaluate(m_a,DataLoader(BaseDataset(X_val,y_val,lambda txts: encode_head512(txts,tok)),batch_size=BATCH_EVAL,shuffle=False))
    r_a=finetune_config("head-512-lr1e-5",m_a,loader_a,val_fn_a,y_val,epochs=3,lr=1e-5,batch_size=BATCH_TRAIN)
    probs_a,_=val_fn_a(); th_a,acc_a,f1_a=search_threshold(probs_a,y_val)
    preds_a=(probs_a>=th_a).astype(int); _,prec_a,rec_a,_,cm_a=compute_metrics(y_val,preds_a)
    all_metrics.append({"config_name":"head-512-lr1e-5","input_strategy":"head-512","aggregation":"N/A","lr":1e-5,"epochs":3,"batch_size":BATCH_TRAIN,"threshold":th_a,"val_accuracy":acc_a,"val_precision":prec_a,"val_recall":rec_a,"val_f1":f1_a,"val_loss":r_a["val_loss"],"train_time":r_a["total_time"],"cm":cm_a,"model":m_a})
    for h in r_a["history"]: h["config_name"]="head-512-lr1e-5"; all_history.append(h)
    if acc_a>best_overall_acc: best_overall_acc=acc_a; best_overall=("head-512-lr1e-5",m_a,th_a,acc_a,f1_a,cm_a)

    # ---- Config B: head-tail-512, lr=1e-5 ----
    print("\n[5] 配置B: head-tail-512, lr=1e-5")
    m_b=copy.deepcopy(model); m_b.train()
    ds_b=BaseDataset(X_tr,y_tr,lambda txts: encode_headtail512(txts,tok))
    loader_b=DataLoader(ds_b,batch_size=BATCH_TRAIN,shuffle=True)
    def val_fn_b(): return evaluate(m_b,DataLoader(BaseDataset(X_val,y_val,lambda txts: encode_headtail512(txts,tok)),batch_size=BATCH_EVAL,shuffle=False))
    r_b=finetune_config("head-tail-512-lr1e-5",m_b,loader_b,val_fn_b,y_val,epochs=3,lr=1e-5,batch_size=BATCH_TRAIN)
    probs_b,_=val_fn_b(); th_b,acc_b,f1_b=search_threshold(probs_b,y_val)
    preds_b=(probs_b>=th_b).astype(int); _,prec_b,rec_b,_,cm_b=compute_metrics(y_val,preds_b)
    all_metrics.append({"config_name":"head-tail-512-lr1e-5","input_strategy":"head-tail-512","aggregation":"N/A","lr":1e-5,"epochs":3,"batch_size":BATCH_TRAIN,"threshold":th_b,"val_accuracy":acc_b,"val_precision":prec_b,"val_recall":rec_b,"val_f1":f1_b,"val_loss":r_b["val_loss"],"train_time":r_b["total_time"],"cm":cm_b,"model":m_b})
    for h in r_b["history"]: h["config_name"]="head-tail-512-lr1e-5"; all_history.append(h)
    if acc_b>best_overall_acc: best_overall_acc=acc_b; best_overall=("head-tail-512-lr1e-5",m_b,th_b,acc_b,f1_b,cm_b)

    # ---- Config C: head-tail-512, lr=2e-5 ----
    print("\n[6] 配置C: head-tail-512, lr=2e-5")
    m_c=copy.deepcopy(model); m_c.train()
    ds_c=BaseDataset(X_tr,y_tr,lambda txts: encode_headtail512(txts,tok))
    loader_c=DataLoader(ds_c,batch_size=BATCH_TRAIN,shuffle=True)
    def val_fn_c(): return evaluate(m_c,DataLoader(BaseDataset(X_val,y_val,lambda txts: encode_headtail512(txts,tok)),batch_size=BATCH_EVAL,shuffle=False))
    r_c=finetune_config("head-tail-512-lr2e-5",m_c,loader_c,val_fn_c,y_val,epochs=3,lr=2e-5,batch_size=BATCH_TRAIN)
    probs_c,_=val_fn_c(); th_c,acc_c,f1_c=search_threshold(probs_c,y_val)
    preds_c=(probs_c>=th_c).astype(int); _,prec_c,rec_c,_,cm_c=compute_metrics(y_val,preds_c)
    all_metrics.append({"config_name":"head-tail-512-lr2e-5","input_strategy":"head-tail-512","aggregation":"N/A","lr":2e-5,"epochs":3,"batch_size":BATCH_TRAIN,"threshold":th_c,"val_accuracy":acc_c,"val_precision":prec_c,"val_recall":rec_c,"val_f1":f1_c,"val_loss":r_c["val_loss"],"train_time":r_c["total_time"],"cm":cm_c,"model":m_c})
    for h in r_c["history"]: h["config_name"]="head-tail-512-lr2e-5"; all_history.append(h)
    if acc_c>best_overall_acc: best_overall_acc=acc_c; best_overall=("head-tail-512-lr2e-5",m_c,th_c,acc_c,f1_c,cm_c)

    # ---- Config D: chunk-512, lr=1e-5 ----
    print("\n[7] 配置D: chunk-512, lr=1e-5")
    # Build chunk datasets
    print("  构建训练 chunks...")
    chunk_val_data=[]; val_chunks_total=0
    for txt,lab in zip(X_val,y_val):
        chunks=chunk_document(txt,tok,max_len=512,stride=256,max_chunks=12)
        chunk_val_data.append((chunks,lab)); val_chunks_total+=len(chunks)
    avg_vc=val_chunks_total/len(X_val)
    print(f"  验证集 chunk stats: total={val_chunks_total} avg={avg_vc:.1f}/doc")
    chunk_train_ds=ChunkTrainDataset(X_tr,y_tr,tok,max_len=512,stride=256,max_chunks=6)
    print(f"  训练 chunks: {len(chunk_train_ds)} total (avg={len(chunk_train_ds)/len(X_tr):.1f}/doc)")

    m_d=copy.deepcopy(model); m_d.train()
    loader_d=DataLoader(chunk_train_ds,batch_size=BATCH_TRAIN,shuffle=True)
    # val fn for chunk
    def make_chunk_val_fn(model):
        def f(): return evaluate_chunk(model,chunk_val_data,"mean")
        return f
    # We'll test all 3 aggregations per epoch
    # Simplified: train on chunks, validate with mean aggregation for checkpointing
    opt_d=torch.optim.AdamW(m_d.parameters(),lr=1e-5,weight_decay=0.01)
    num_steps_d=3*len(loader_d); warmup_d=max(1,int(num_steps_d*0.06))
    sched_d=torch.optim.lr_scheduler.LambdaLR(opt_d,lambda s: s/max(1,warmup_d) if s<warmup_d else max(0.0,1.0-(s-warmup_d)/(num_steps_d-warmup_d)))
    hist_d=[]; best_acc_d=0.0; best_state_d=None; t0d=time.time()

    for ep in range(1,4):
        t_ep=time.time()
        train_loss=train_one_epoch(m_d,loader_d,opt_d,sched_d)
        # Validate with all 3 aggregations
        for agg in ["mean","max","top2-mean"]:
            probs,labels=evaluate_chunk(m_d,chunk_val_data,agg)
            th,acc,f1=search_threshold(probs,labels)
            print(f"    ep{ep} {agg}: acc={acc:.4f}(th={th:.2f}) f1={f1:.4f}")
            if acc>best_acc_d: best_acc_d=acc; best_state_d=copy.deepcopy(m_d.state_dict()); best_th_d=th; best_agg_d=agg
        hist_d.append({"epoch":ep,"train_loss":train_loss})
    total_d=time.time()-t0d
    # Final evaluation with best aggregation
    for agg in ["mean","max","top2-mean"]:
        probs,labels=evaluate_chunk(m_d,chunk_val_data,agg)
        th,acc,f1=search_threshold(probs,labels)
        preds=(probs>=th).astype(int); _,prec,rec,_,cm=compute_metrics(labels,preds)
        all_metrics.append({"config_name":f"chunk-512-{agg}","input_strategy":"chunk-512","aggregation":agg,"lr":1e-5,"epochs":3,"batch_size":12,"threshold":th,"val_accuracy":acc,"val_precision":prec,"val_recall":rec,"val_f1":f1,"val_loss":0.0,"train_time":total_d,"cm":cm,"model":m_d})
        if acc>best_overall_acc: best_overall_acc=acc; best_overall=(f"chunk-512-{agg}",m_d,th,acc,f1,cm)

    print(f"\n  最优 chunk 聚合: {best_agg_d} acc={best_acc_d:.4f}")

    # ---- Save results ----
    print("\n[8] 保存结果")
    df_hist=pd.DataFrame(all_history)
    df_hist.to_csv(OUTPUT_DIR/"training_history.csv",index=False)
    # metrics CSV
    rows_for_csv=[]
    for m in all_metrics:
        rows_for_csv.append({k:v for k,v in m.items() if k not in ("model","cm")})
    df_metrics=pd.DataFrame(rows_for_csv)
    df_metrics.to_csv(OUTPUT_DIR/"desklib_finetune_metrics.csv",index=False)
    # chunk stats
    df_chunk=pd.DataFrame([{"split":"train","num_docs":len(X_tr),"total_chunks":len(chunk_train_ds),"avg":len(chunk_train_ds)/len(X_tr)},
                           {"split":"val","num_docs":len(X_val),"total_chunks":val_chunks_total,"avg":avg_vc}])
    df_chunk.to_csv(OUTPUT_DIR/"chunk_statistics.csv",index=False)
    print("  ✓ csv files saved")

    # ---- Charts ----
    print("\n[9] 图表")
    all_rows=[{"label":"LSVC-Cfg9\nStep3最优","accuracy":0.998233,"f1":0.998092},
              {"label":"LinearSVC\nStep2基线","accuracy":0.997500,"f1":0.997299},
              {"label":"TextCNN-512\nStep3.5","accuracy":0.994667,"f1":0.994253},
              {"label":"Desklib Direct\nStep3.7直接迁移","accuracy":acc_d,"f1":f1_d}]
    for m in all_metrics:
        lbl=f"{m['input_strategy']}\n{m['aggregation'] if m['aggregation']!='N/A' else ''}\nlr={m['lr']}"
        all_rows.append({"label":lbl.strip(),"accuracy":m["val_accuracy"],"f1":m["val_f1"]})

    plot_bar_comparison(all_rows,"Desklib微调模型准确率对比","准确率",OUTPUT_DIR/"desklib_finetune_accuracy_comparison.png","Blues","accuracy")
    plot_bar_comparison(all_rows,"Desklib微调模型F1值对比","F1值",OUTPUT_DIR/"desklib_finetune_f1_comparison.png","Greens","f1")

    # Best conf matrix
    best_cfg_name,best_model,best_th,best_acc,best_f1,best_cm=best_overall
    plot_cm(best_cm,f"Desklib微调最优配置混淆矩阵 — {best_cfg_name}",OUTPUT_DIR/"desklib_finetune_confusion_matrix_best.png")

    # Threshold search for best
    if best_cfg_name.startswith("chunk"):
        agg=best_cfg_name.split("-")[-1]
        probs_best,_=evaluate_chunk(best_model,chunk_val_data,agg)
    elif "head-tail" in best_cfg_name:
        probs_best,_=evaluate(best_model,DataLoader(BaseDataset(X_val,y_val,lambda txts: encode_headtail512(txts,tok)),batch_size=24,shuffle=False))
    else:
        probs_best,_=evaluate(best_model,DataLoader(BaseDataset(X_val,y_val,lambda txts: encode_head512(txts,tok)),batch_size=24,shuffle=False))
    ths=np.arange(0.50,1.00,0.01); accs=[accuracy_score(y_val,(probs_best>=t).astype(int)) for t in ths]
    plot_threshold(ths,accs,best_th,OUTPUT_DIR/"desklib_finetune_threshold_search.png")

    # Chunk aggregation comparison
    chunk_rows=[r for r in all_rows if "chunk-512" in r.get("label","")]
    if chunk_rows:
        chart_rows=[]
        for m in all_metrics:
            if m["input_strategy"]=="chunk-512":
                chart_rows.append({"label":f"chunk-512\n{m['aggregation']}\nlr={m['lr']}","accuracy":m["val_accuracy"],"f1":m["val_f1"]})
        plot_bar_comparison(chart_rows,"Desklib分块聚合策略准确率对比","准确率",OUTPUT_DIR/"desklib_chunk_aggregation_comparison.png","Oranges","accuracy")

    # vs all — use all_rows data
    vs_dedup = [r for r in all_rows if any(
        kw in r["label"] for kw in ["LSVC-Cfg9", "LinearSVC", "TextCNN-512", "Desklib Direct"]
    )]
    vs_dedup.append({"label": f"{best_cfg_name}\nDesklib微调最优", "accuracy": best_acc, "f1": best_f1})
    # dedupe labels
    seen_labels = set()
    vs_unique = []
    for r in vs_dedup:
        if r["label"] not in seen_labels:
            seen_labels.add(r["label"])
            vs_unique.append(r)
    plot_bar_comparison(vs_unique, "Desklib微调与主要模型准确率对比", "准确率",
                        OUTPUT_DIR / "desklib_finetune_vs_all_models.png", "Blues", "accuracy")

    # Save best model
    torch.save(best_model.state_dict(),OUTPUT_DIR/"best_desklib_finetuned_model.pt")
    tok.save_pretrained(str(OUTPUT_DIR/"best_desklib_finetuned_tokenizer"))
    print("  ✓ all charts and model saved")

    # ---- Report ----
    print("\n[10] 报告")
    ls_better=best_acc>0.998233
    with open(OUTPUT_DIR/"exp8_step38_desklib_finetune_report.txt","w",encoding="utf-8") as f:
        f.write(f"""实验8 第三点八阶段：Desklib 监督微调 报告
{'='*70}
一、直接迁移复现
  Desklib 直接迁移 (Step3.7): acc={acc_d:.4f} f1={f1_d:.4f} th={th_d:.2f}

二、微调结果
  配置A (head-512, lr=1e-5):  acc={acc_a:.4f} f1={f1_a:.4f} th={th_a:.2f}
  配置B (head-tail-512, lr=1e-5): acc={acc_b:.4f} f1={f1_b:.4f} th={th_b:.2f}
  配置C (head-tail-512, lr=2e-5): acc={acc_c:.4f} f1={f1_c:.4f} th={th_c:.2f}
  配置D 最佳 (chunk-512, {best_agg_d}): acc={best_acc_d:.4f}

三、最优配置
  {best_cfg_name}
  accuracy={best_acc:.4f} f1={best_f1:.4f} threshold={best_th:.2f}
  confusion_matrix: {best_cm.tolist()}

四、对比
  Desklib微调最优:    acc={best_acc:.4f}
  Desklib直接迁移:    acc={acc_d:.4f}  (提升 {best_acc-acc_d:+.4f})
  TextCNN-512:        acc=0.994667
  LinearSVC Step2:    acc=0.997500
  LSVC-Cfg9 Step3:    mean_acc=0.998233
""")
        if ls_better: f.write("  ✓ Desklib微调超过 LSVC-Cfg9！\n")
        elif best_acc>0.9975: f.write("  ✓ 超过 Step2 LinearSVC，未超过 LSVC-Cfg9\n")
        else: f.write("  ✗ 未超过传统模型。可能原因：n-gram特征在该任务上已饱和，512 token限制导致信息损失\n")
        f.write(f"\n五、建议\n  最终pred.txt: {'推荐使用Desklib微调模型' if ls_better else '推荐使用LSVC-Cfg9'}\n")

    # best config txt
    with open(OUTPUT_DIR/"best_desklib_finetuned_config.txt","w",encoding="utf-8") as f:
        f.write(f"""最优微调配置
==========
配置: {best_cfg_name}
accuracy: {best_acc:.4f}
f1: {best_f1:.4f}
threshold: {best_th:.2f}
cm: {best_cm.tolist()}
超过 LSVC-Cfg9: {'是' if ls_better else '否'}
推荐用于pred.txt: {'是' if ls_better else '否'}
""")

    print("\n"+"="*60)
    print(f"完成！最优: {best_cfg_name} acc={best_acc:.4f}")
    if ls_better: print("Desklib微调超过 LSVC-Cfg9！")
    print(f"输出: {OUTPUT_DIR}"); print("="*60)

if __name__=="__main__": main()
