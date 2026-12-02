"""Differentiable coverage of correct, confident matches on both synthetic views."""
import torch
import torch.nn.functional as F


def _tiles(xy):
    bins=((xy.detach()+1)*2).floor().long().clamp(0,3)
    return F.one_hot(bins[...,0]+4*bins[...,1],16).float()


def spread_inlier_loss(flow, certainty, gt, visible, tolerance=.04):
    b,_,h,w=flow.shape
    # Sample the same source centres from every tensor; avoid blending adjacent flows.
    def centres(size):
        return ((torch.arange(min(size,40),device=flow.device)+.5)*size/min(size,40)).long()
    rows,cols=centres(h),centres(w)
    def pick(x):
        return x.index_select(1,rows).index_select(2,cols)
    pred=pick(flow.permute(0,2,3,1)).float().reshape(b,-1,2)
    xy=pick(gt.detach()).float().reshape(b,-1,2)
    valid=(pick(visible.detach()).reshape(b,-1)>.99)&(xy.abs()<=1).all(-1)
    confidence=pick(certainty[:,0]).reshape(b,-1).float().sigmoid()
    distance_sq=(pred-xy).square().sum(-1)
    close=(1+distance_sq/tolerance**2).reciprocal()
    correct_mass=confidence*close
    yy,xx=torch.meshgrid(2*(rows+.5)/h-1,2*(cols+.5)/w-1,indexing='ij')
    src=torch.stack([xx,yy],-1).reshape(1,-1,2).expand(b,-1,-1)

    def covered(grid):
        membership=_tiles(grid)*valid[...,None]
        counts=membership.sum(1)
        allowed=counts>=4
        # Use a per-cell mean; many inliers in a single small patch cannot pay for other cells.
        means=(membership*correct_mass[...,None]).sum(1)/counts.clamp_min(1)
        loss=-means.clamp_min(1e-7).log()
        return (loss*allowed).sum(1)/allowed.sum(1).clamp_min(1),allowed.sum(1)
    src_loss,src_tiles=covered(src);dst_loss,dst_tiles=covered(xy)
    active=(src_tiles>=3)&(dst_tiles>=3)
    wrong_conf=(confidence*(1-close.detach())*valid).sum(1)/valid.sum(1).clamp_min(1)
    per_image=(src_loss+dst_loss)*.5+wrong_conf
    loss=(per_image*active).sum()/active.sum().clamp_min(1)
    return loss, {'spread_active':active.float().mean(),'spread_src_tiles':src_tiles.float().mean(),
                  'spread_dst_tiles':dst_tiles.float().mean(),'spread_wrong_confidence':wrong_conf.mean().detach()}
