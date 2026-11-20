"""Streaming (Triton) kernel for the grouping loss KL(u_c || w_c) over all key cells.

The forward streams over key cells with an online log-sum-exp (no (Q,S) matrix is stored);
the backward recomputes the probabilities per key block. Only fp32 identity codes with
d = 16 on CUDA take the kernel path; everything else falls back to the reference
``consensus.grouping_kl``.
Embeddings are centred by their mean before the kernel: squared-distance weights are
invariant to a common translation, and centring reduces cancellation.
"""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from augur.model.consensus import grouping_kl as reference_pool_kl

@triton.jit
def _kl_fwd(Q,K,NORM,LSE,MU,M:tl.constexpr,N:tl.constexpr,D:tl.constexpr,
            BM:tl.constexpr=16,BN:tl.constexpr=128):
    i=tl.program_id(0)*BM+tl.arange(0,BM)
    dd=tl.arange(0,D)
    q=tl.load(Q+i[:,None]*D+dd[None,:],i[:,None]<M,0)
    mx=tl.full((BM,),-float('inf'),tl.float32)
    mass=tl.zeros((BM,),tl.float32)
    acc=tl.zeros((BM,D),tl.float32)
    for j0 in range(tl.cdiv(N,BN)):
        j=j0*BN+tl.arange(0,BN)
        k=tl.load(K+j[:,None]*D+dd[None,:],j[:,None]<N,0)
        score=2*tl.dot(q,tl.trans(k),input_precision='ieee')-tl.load(NORM+j,j<N,0)[None,:]
        score=tl.where(j[None,:]<N,score,-float('inf'))
        newmx=tl.maximum(mx,tl.max(score,1))
        alpha=tl.exp(mx-newmx)
        prob=tl.exp(score-newmx[:,None])
        mass=mass*alpha+tl.sum(prob,1)
        acc=acc*alpha[:,None]+tl.dot(prob,k,input_precision='ieee')
        mx=newmx
    tl.store(LSE+i,mx+tl.log(mass),i<M)
    tl.store(MU+i[:,None]*D+dd[None,:],acc/mass[:,None],i[:,None]<M)


@triton.jit
def _kl_bwd_k(Q,K,NORM,LSE,GQ,GK,NG,GRAD,DK,M:tl.constexpr,N:tl.constexpr,D:tl.constexpr,
              BM:tl.constexpr=32,BN:tl.constexpr=64):
    j=tl.program_id(0)*BN+tl.arange(0,BN)
    dd=tl.arange(0,D)
    k=tl.load(K+j[:,None]*D+dd[None,:],j[:,None]<N,0)
    norm=tl.load(NORM+j,j<N,0)
    gk=tl.load(GK+j,j<N,-1)
    acc=tl.zeros((BN,D),tl.float32)
    sums=tl.zeros((BN,),tl.float32)
    for i0 in range(tl.cdiv(M,BM)):
        i=i0*BM+tl.arange(0,BM)
        q=tl.load(Q+i[:,None]*D+dd[None,:],i[:,None]<M,0)
        score=2*tl.dot(k,tl.trans(q),input_precision='ieee')-norm[:,None]
        lse=tl.load(LSE+i,i<M,0)
        prob=tl.exp(score-lse[None,:])
        gq=tl.load(GQ+i,i<M,0)
        ng=tl.load(NG+gq)
        target=(gk[:,None]==gq[None,:]).to(tl.float32)/ng[None,:]
        grad=tl.load(GRAD+i,i<M,0)
        coef=tl.where(i[None,:]<M,(prob-target)*grad[None,:],0.)
        sums+=tl.sum(coef,1)
        acc+=tl.dot(coef,q,input_precision='ieee')
    tl.store(DK+j[:,None]*D+dd[None,:],2*(acc-k*sums[:,None]),j[:,None]<N)


class _GroupingKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,gq,gk):
        assert q.dtype == k.dtype == torch.float32 and q.shape[1] == k.shape[1] == 16
        q,k,gq,gk=q.contiguous(),k.contiguous(),gq.contiguous(),gk.contiguous()
        M,N=q.shape[0],k.shape[0]
        groups=int(gk.max())+1
        ng=torch.bincount(gk,minlength=groups).to(q.dtype)
        norm=(k*k).sum(1)
        mean=torch.zeros(groups,16,device=k.device,dtype=torch.float64).index_add_(0,gk,k.double())
        mean=(mean/ng[:,None].clamp_min(1)).float()
        mean_norm=torch.zeros(groups,device=k.device,dtype=torch.float64).index_add_(0,gk,norm.double())
        mean_norm=(mean_norm/ng.clamp_min(1)).float()
        lse=torch.empty(M,device=q.device,dtype=q.dtype)
        mu=torch.empty_like(q)
        _kl_fwd[(triton.cdiv(M,16),)](q,k,norm,lse,mu,M,N,16,num_warps=4,
                                     num_stages=1, enable_fp_fusion=False)
        out=lse-2*(q*mean[gq]).sum(1)+mean_norm[gq]-ng[gq].log()
        ctx.save_for_backward(q,k,gq,gk,norm,ng,lse,mu,mean)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        q,k,gq,gk,norm,ng,lse,mu,mean=ctx.saved_tensors
        grad=grad.contiguous()
        dq=2*grad[:,None]*(mu-mean[gq])
        dk=torch.empty_like(k)
        _kl_bwd_k[(triton.cdiv(len(k),64),)](q,k,norm,lse,gq,gk,ng,grad,dk,
            len(q),len(k),16,num_warps=4,num_stages=1,enable_fp_fusion=False)
        return dq,dk,None,None


def grouping_kl_streaming(q,k,gq,gk):
    """Grouping KL (Q,) of queries q (Q,16) against all keys k (S,16); Triton kernel for fp32 CUDA inputs, reference otherwise."""
    if not (q.is_cuda and k.is_cuda and q.dtype==k.dtype==torch.float32
            and q.shape[1]==k.shape[1]==16):
        return reference_pool_kl(q,k,gq,gk)
    # Squared-distance weights are invariant to a common translation. Centering
    # reduces cancellation for embeddings with large common offsets. This is
    # differentiable (including the anchor); no gradients are detached.
    anchor=k.double().mean(0,keepdim=True).to(k.dtype)
    return _GroupingKL.apply(q-anchor,k-anchor,gq,gk)
