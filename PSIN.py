# psin.py
# Implementação inspirada no artigo "Divide-and-Conquer: Post-User Interaction Network for Fake News Detection on Social media"
# Dependências: torch >=1.7
# Autor: ChatGPT (exemplo educacional)

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

# ---------------------------
# Utility: Gradient Reversal
# ---------------------------
class GradientReversal(Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None

def grl(x, lambda_):
    return GradientReversal.apply(x, lambda_)

# ---------------------------
# Text encoder: simple CNN (as paper)
# ---------------------------
class TextCNNEncoder(nn.Module):
    def __init__(self, vocab_dim, embed_dim=100, num_filters=100, kernel_sizes=(3,4,5), dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_dim, embed_dim)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, num_filters, k, padding=k-1) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.out_dim = num_filters * len(kernel_sizes)
    def forward(self, token_ids): # token_ids: (B, L) long
        # B x L -> B x embed_dim x L
        emb = self.embedding(token_ids).transpose(1,2)
        conv_outs = []
        for conv in self.convs:
            x = F.relu(conv(emb))  # B x num_filters x L
            x = F.max_pool1d(x, kernel_size=x.size(2)).squeeze(2)  # B x num_filters
            conv_outs.append(x)
        out = torch.cat(conv_outs, dim=1)  # B x out_dim
        return self.dropout(out)

# ---------------------------
# Hybrid Node Feature Encoder (HNFD)
# Combines text embedding with meta features + gating as paper
# ---------------------------
class HybridNodeEncoder(nn.Module):
    def __init__(self, text_encoder_out_dim, meta_dim, hidden_dim):
        super().__init__()
        self.meta_proj = nn.Linear(meta_dim, hidden_dim)
        self.gate_proj = nn.Linear(meta_dim, 1)
        self.text_proj = nn.Linear(text_encoder_out_dim, hidden_dim)
        self.out_dim = hidden_dim * 2  # concat of gated text + meta-proj
    def forward(self, text_feat, meta_feat):
        # text_feat: (num_nodes, T)
        # meta_feat: (num_nodes, M)
        gate = torch.sigmoid(self.gate_proj(meta_feat))   # (N,1)
        text_h = F.relu(self.text_proj(text_feat))        # (N, H)
        gated_text = gate * text_h                        # (N, H)
        meta_h = F.relu(self.meta_proj(meta_feat))        # (N, H)
        combined = torch.cat([gated_text, meta_h], dim=1) # (N, 2H)
        return combined

# ---------------------------
# GATv2-like attention (single-head) with depth-aware bias for Tree-GAT
# We'll implement a multi-head wrapper as needed.
# ---------------------------
class DepthAwareGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, depth_buckets=10, add_residual=True):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_vec = nn.Linear(out_dim*2 + depth_buckets, 1, bias=False)  # combine source,target,depth-onehot
        self.depth_buckets = depth_buckets
        self.add_residual = add_residual
        if add_residual:
            self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
    def forward(self, H, adj, depth_rel):
        # H: (N, in_dim)
        # adj: (N, N) 0/1 mask (torch float)
        # depth_rel: (N, N) integer relative depth index in [0, depth_buckets-1] (long)
        N = H.size(0)
        Wh = self.W(H)  # (N, out_dim)
        # Prepare pairwise concat: efficient compute using broadcasting
        a_input = torch.cat([Wh.unsqueeze(1).repeat(1,N,1), Wh.unsqueeze(0).repeat(N,1,1)], dim=2) # (N,N,2*out_dim)
        # One-hot depth
        depth_onehot = F.one_hot(depth_rel.clamp(0,self.depth_buckets-1), num_classes=self.depth_buckets).float() # (N,N,D)
        a_in = torch.cat([a_input, depth_onehot], dim=2) # (N,N,2*out_dim+D)
        e = self.attn_vec(a_in).squeeze(2)  # (N,N)
        e = e.masked_fill(adj==0, float('-inf'))
        alpha = F.softmax(e, dim=1)  # row-normalize (i attends over neighbors j) -> shape (N,N)
        out = alpha @ Wh  # (N, out_dim)
        if self.add_residual:
            out = out + (self.res_proj(H) if not isinstance(self.res_proj, nn.Identity) else H)
        return F.elu(out)

class DepthAwareGAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=2, depth_buckets=20):
        super().__init__()
        layers = []
        last = in_dim
        for i in range(num_layers):
            layers.append(DepthAwareGATLayer(last, hidden_dim, depth_buckets))
            last = hidden_dim
        self.layers = nn.ModuleList(layers)
        self.out_dim = last
    def forward(self, H, adj, depth_rel):
        x = H
        for layer in self.layers:
            x = layer(x, adj, depth_rel)
        return x

# ---------------------------
# Relational GAT (R-GAT) for user graph: uses different attention vectors per relation type
# relation types: 0=follow,1=followed,2=friend (as paper)
# ---------------------------
class RelationalGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, num_rel=3, add_residual=True):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        # per relation attention vectors
        self.attn_vecs = nn.ModuleList([nn.Linear(out_dim*2, 1, bias=False) for _ in range(num_rel)])
        self.num_rel = num_rel
        self.add_residual = add_residual
        if add_residual:
            self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
    def forward(self, H, adj_list):
        # adj_list: list of adjacency matrices for each relation, each (N,N) float mask
        Wh = self.W(H)  # (N,out)
        N = H.size(0)
        out_accum = torch.zeros_like(Wh)
        total_mask = sum([adj for adj in adj_list])  # sum of adjacency masks
        for r, adj in enumerate(adj_list):
            if adj.sum() == 0:
                continue
            # compute e_ij for edges where adj==1
            a_input = torch.cat([Wh.unsqueeze(1).repeat(1,N,1), Wh.unsqueeze(0).repeat(N,1,1)], dim=2) # (N,N,2*out)
            e = self.attn_vecs[r](a_input).squeeze(2) # (N,N)
            e = e.masked_fill(adj==0, float('-inf'))
            alpha = F.softmax(e, dim=1)
            out_r = alpha @ Wh  # (N,out)
            out_accum = out_accum + out_r * (adj.sum()/(total_mask.sum()+1e-12))
        if self.add_residual:
            out_accum = out_accum + (self.res_proj(H) if not isinstance(self.res_proj, nn.Identity) else H)
        return F.elu(out_accum)

class RelationalGAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=2, num_rel=3):
        super().__init__()
        layers = []
        last = in_dim
        for i in range(num_layers):
            layers.append(RelationalGATLayer(last, hidden_dim, num_rel))
            last = hidden_dim
        self.layers = nn.ModuleList(layers)
        self.out_dim = last
    def forward(self, H, adj_list):
        x = H
        for layer in self.layers:
            x = layer(x, adj_list)
        return x

# ---------------------------
# Post-User Interaction Fusion (GAT on bipartite graph after projections)
# We'll construct bipartite adjacency as block matrix and apply a GAT-like layer (shared).
# ---------------------------
class FusionGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.attn = nn.Linear(out_dim*2, 1, bias=False)
    def forward(self, H, adj):
        # H: (N_total, in_dim) where N_total = M_posts + N_users
        Wh = self.W(H)
        N = Wh.size(0)
        a_input = torch.cat([Wh.unsqueeze(1).repeat(1,N,1), Wh.unsqueeze(0).repeat(N,1,1)], dim=2)
        e = self.attn(a_input).squeeze(2)
        e = e.masked_fill(adj==0, float('-inf'))
        alpha = F.softmax(e, dim=1)
        out = alpha @ Wh
        return F.elu(out)

class PostUserFusion(nn.Module):
    def __init__(self, post_dim, user_dim, hidden_dim, fusion_layers=1):
        super().__init__()
        self.post_proj = nn.Linear(post_dim, hidden_dim)
        self.user_proj = nn.Linear(user_dim, hidden_dim)
        self.layers = nn.ModuleList([FusionGATLayer(hidden_dim, hidden_dim) for _ in range(fusion_layers)])
        self.out_dim = hidden_dim
    def forward(self, post_H, user_H, bipartite_adj):
        # post_H: (M, post_dim), user_H: (N, user_dim)
        Pp = self.post_proj(post_H)
        Up = self.user_proj(user_H)
        H = torch.cat([Pp, Up], dim=0)  # (M+N, hidden)
        x = H
        # bipartite_adj is block [[0, A^T], [A, 0]] as per paper
        for layer in self.layers:
            x = layer(x, bipartite_adj)
        M = post_H.size(0)
        post_out = x[:M]
        user_out = x[M:]
        # concat skip connection
        post_final = torch.cat([post_H, post_out], dim=1)
        user_final = torch.cat([user_H, user_out], dim=1)
        return post_final, user_final

# ---------------------------
# Global Attention Pool (to get fixed-size vector)
# ---------------------------
class GlobalAttentionPool(nn.Module):
    def __init__(self, in_dim, hidden=128):
        super().__init__()
        self.ff = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden,1))
    def forward(self, H):
        # H: (N, in_dim)
        scores = self.ff(H).squeeze(1)   # (N,)
        alpha = torch.softmax(scores, dim=0).unsqueeze(1) # (N,1)
        out = (alpha * H).sum(dim=0)     # (in_dim,)
        return out

# ---------------------------
# PSIN Model assembling everything
# ---------------------------
class PSIN(nn.Module):
    def __init__(self,
                 text_encoder_vocab,
                 text_embed_dim=100,
                 text_cnn_filters=100,
                 meta_post_dim=16,
                 meta_user_dim=8,
                 node_hidden=128,
                 tree_layers=2,
                 user_layers=2,
                 fusion_hidden=128,
                 grl_lambda=1.0,
                 topic_num=5):
        super().__init__()
        # text encoders (share or separate? paper uses common textual encoder; we define two instances)
        self.post_text_enc = TextCNNEncoder(text_encoder_vocab, embed_dim=text_embed_dim,
                                            num_filters=text_cnn_filters, kernel_sizes=(3,4,5))
        self.user_text_enc = TextCNNEncoder(text_encoder_vocab, embed_dim=text_embed_dim,
                                            num_filters=text_cnn_filters, kernel_sizes=(3,4,5))
        text_out = self.post_text_enc.out_dim
        # Hybrid encoders
        self.post_hn = HybridNodeEncoder(text_out, meta_post_dim, node_hidden)
        self.user_hn = HybridNodeEncoder(self.user_text_enc.out_dim, meta_user_dim, node_hidden)
        # Tree-GAT and R-GAT
        self.tree_gat = DepthAwareGAT(self.post_hn.out_dim, node_hidden, num_layers=tree_layers, depth_buckets=20)
        self.r_gat = RelationalGAT(self.user_hn.out_dim, node_hidden, num_layers=user_layers, num_rel=3)
        # Fusion
        self.fusion = PostUserFusion(self.tree_gat.out_dim + self.post_hn.out_dim,  # note we may concat later
                                     self.r_gat.out_dim + self.user_hn.out_dim,
                                     fusion_hidden,
                                     fusion_layers=1)
        # Pools
       # Dimensões corretas após fusão e pooling
        post_dim = self.fusion.out_dim + self.tree_gat.out_dim + self.post_hn.out_dim
        user_dim = self.fusion.out_dim + self.r_gat.out_dim + self.user_hn.out_dim

        self.post_pool = GlobalAttentionPool(post_dim)
        self.user_pool = GlobalAttentionPool(user_dim)

        # Cada pool gera um vetor de tamanho post_dim / user_dim
        final_dim = post_dim + user_dim  # soma dos dois vetores concatenados

        # Classificador de veracidade (fake / real)
        self.classifier = nn.Sequential(
            nn.Linear(final_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )

        # Classificador de tópico (adversarial)
        self.grl_lambda = grl_lambda
        self.topic_classifier = nn.Sequential(
            nn.Linear(final_dim, 128),
            nn.ReLU(),
            nn.Linear(128, topic_num)
        )

    def forward(self, post_token_ids, post_meta, post_depth_rel, post_adj, user_token_ids, user_meta, user_adj_list, up_adj):
        """
        Inputs:
         - post_token_ids: (M, L) long
         - post_meta: (M, meta_post_dim) float
         - post_depth_rel: (M, M) long (relative depth index)
         - post_adj: (M, M) float (augmented adjacency)
         - user_token_ids: (N, L) long
         - user_meta: (N, meta_user_dim) float
         - user_adj_list: list of 3 (N,N) float adj matrices (follow, followed, friend)
         - up_adj: (N, M) float bipartite is-author * augmented propagation as in paper
        Returns:
         - logits: (2,) class logits
         - topic_logits: (topic_num,) for adversarial training
         - pooled features z (concat post+user)
        """
        # encode texts
        post_text_feat = self.post_text_enc(post_token_ids)  # (M, text_out)
        user_text_feat = self.user_text_enc(user_token_ids)  # (N, text_out)
        # hybrid node features
        post_h = self.post_hn(post_text_feat, post_meta)     # (M, 2H)
        user_h = self.user_hn(user_text_feat, user_meta)     # (N, 2H)
        # Tree-GAT
        post_tree_h = self.tree_gat(post_h, post_adj, post_depth_rel)  # (M, node_hidden)
        # R-GAT
        user_r_h = self.r_gat(user_h, user_adj_list)  # (N, node_hidden)
        # Prepare concatenations used in fusion: paper concatenates original and graph outputs; we follow pattern
        post_repr = torch.cat([post_h, post_tree_h], dim=1)  # (M, ...)
        user_repr = torch.cat([user_h, user_r_h], dim=1)    # (N, ...)
        # build bipartite block adjacency
        M = post_repr.size(0)
        N = user_repr.size(0)
        top = torch.cat([torch.zeros(M,M, device=post_repr.device), up_adj.t()], dim=1)
        bottom = torch.cat([up_adj, torch.zeros(N,N, device=post_repr.device)], dim=1)
        bip = torch.cat([top, bottom], dim=0)  # (M+N,M+N)
        # Fusion
        post_fused, user_fused = self.fusion(post_repr, user_repr, bip)
        # Pool
        p = self.post_pool(post_fused)  # (post_dim,)
        u = self.user_pool(user_fused)  # (user_dim,)
        z = torch.cat([p, u], dim=0)
        # Classifier (veracity)
        logits = self.classifier(z)
        # topic logits via GRL
        feat_grl = grl(z, self.grl_lambda)
        topic_logits = self.topic_classifier(feat_grl)
        return logits.unsqueeze(0), topic_logits.unsqueeze(0), z.unsqueeze(0)

# ---------------------------
# Example training skeleton
# ---------------------------
def training_step(model, batch, criterion_cls, criterion_topic, opt, device, lambda_topic=0.1):
    """
    batch should contain:
     - post_token_ids (M,L), post_meta (M,pm), post_depth_rel (M,M), post_adj (M,M)
     - user_token_ids (N,L), user_meta (N,um), user_adj_list [3 matrices], up_adj (N,M)
     - label_veracity int (0/1), label_topic int
    """
    model.train()
    opt.zero_grad()
    logits, topic_logits, _ = model(
        batch['post_token_ids'].to(device),
        batch['post_meta'].to(device),
        batch['post_depth_rel'].to(device),
        batch['post_adj'].to(device),
        batch['user_token_ids'].to(device),
        batch['user_meta'].to(device),
        [a.to(device) for a in batch['user_adj_list']],
        batch['up_adj'].to(device),
    )
    vlabel = batch['veracity'].to(device)
    tlabel = batch['topic'].to(device)
    loss_v = criterion_cls(logits.squeeze(0), vlabel)
    # topic classifier loss (we minimize it for topic classifier, but GRL causes feature extractor to maximize it)
    loss_t = criterion_topic(topic_logits.squeeze(0), tlabel)
    loss = loss_v + lambda_topic * loss_t
    loss.backward()
    opt.step()
    return loss_v.item(), loss_t.item()

# ---------------------------
# Minimal example of building random batch to test forward pass
# ---------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # toy sizes
    M = 20   # posts
    N = 10   # users
    L = 30   # token length
    vocab = 10000
    post_meta_dim = 16
    user_meta_dim = 8
    model = PSIN(text_encoder_vocab=vocab,
                 text_embed_dim=50,
                 text_cnn_filters=64,
                 meta_post_dim=post_meta_dim,
                 meta_user_dim=user_meta_dim,
                 node_hidden=64,
                 tree_layers=2,
                 user_layers=2,
                 fusion_hidden=64,
                 grl_lambda=1.0,
                 topic_num=5).to(device)
    # random batch
    batch = {
        'post_token_ids': torch.randint(0, vocab, (M, L), dtype=torch.long),
        'post_meta': torch.randn(M, post_meta_dim),
        'post_depth_rel': torch.randint(0, 20, (M,M), dtype=torch.long),
        'post_adj': (torch.rand(M,M) > 0.7).float(),
        'user_token_ids': torch.randint(0, vocab, (N, L), dtype=torch.long),
        'user_meta': torch.randn(N, user_meta_dim),
        'user_adj_list': [(torch.rand(N,N) > 0.8).float(), (torch.rand(N,N) > 0.9).float(), (torch.rand(N,N) > 0.95).float()],
        'up_adj': (torch.rand(N,M) > 0.9).float(),
        'veracity': torch.tensor([1], dtype=torch.long),
        'topic': torch.tensor([2], dtype=torch.long)
    }
    for k in ['post_token_ids','user_token_ids']:
        batch[k] = batch[k].long()
    model.eval()
    with torch.no_grad():
        logits, topic_logits, z = model(batch['post_token_ids'].to(device), batch['post_meta'].to(device),
                                       batch['post_depth_rel'].to(device), batch['post_adj'].to(device),
                                       batch['user_token_ids'].to(device), batch['user_meta'].to(device),
                                       [a.to(device) for a in batch['user_adj_list']], batch['up_adj'].to(device))
        print("logits", logits.shape, "topic_logits", topic_logits.shape, "z", z.shape)
    print("PSIN forward OK")
