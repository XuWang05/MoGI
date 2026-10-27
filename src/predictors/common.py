import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, LGConv, SAGEConv
class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers, dropout):
        super(GCN, self).__init__()
        self.convs = nn.ModuleList()
        self.dropout = dropout

        # Input Layer
        self.convs.append(GCNConv(in_dim, hidden_dim))
        # Hidden Layers
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        self.vision_head = nn.Linear(hidden_dim, hidden_dim)
        self.text_head = nn.Linear(hidden_dim, hidden_dim)

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        
    def forward(self, x, edge_index, use_subgraph=False):
        for i, conv in enumerate(self.convs):     
            x = conv(x, edge_index.to(x.device))
            if i != len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        x_vision = F.dropout(F.relu(self.vision_head(x)), p=self.dropout, training=self.training)
        x_text = F.dropout(F.relu(self.text_head(x)), p=self.dropout, training=self.training)

        return x, x_vision, x_text 

class GraphSAGE(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers, dropout):
        super(GraphSAGE, self).__init__()
        self.convs = nn.ModuleList()
        self.dropout = dropout

        self.convs.append(SAGEConv(in_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))
        
        self.vision_head = nn.Linear(hidden_dim, hidden_dim)
        self.text_head = nn.Linear(hidden_dim, hidden_dim)

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
    def forward(self, x, edge_index, use_subgraph=False):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        x_vision = F.dropout(F.relu(self.vision_head(x)), p=self.dropout, training=self.training)
        x_text = F.dropout(F.relu(self.text_head(x)), p=self.dropout, training=self.training)

        return x, x_vision, x_text

class GAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers, heads, dropout, att_dropout=0):
        super(GAT, self).__init__()
        self.convs = nn.ModuleList()
        self.dropout = dropout
        
        self.convs.append(GATConv(in_dim, hidden_dim, heads=heads, dropout=att_dropout))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads, dropout=att_dropout))
        self.convs.append(GATConv(hidden_dim * heads, hidden_dim, heads=1, dropout=att_dropout))

        self.vision_head = nn.Linear(hidden_dim, hidden_dim)
        self.text_head = nn.Linear(hidden_dim, hidden_dim)
    
    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
    def forward(self, x, edge_index, use_subgraph=False):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        x_vision = F.dropout(F.relu(self.vision_head(x)), p=self.dropout, training=self.training)
        x_text = F.dropout(F.relu(self.text_head(x)), p=self.dropout, training=self.training)

        return x, x_vision, x_text
    
class HGNNLayer(nn.Module):
    def __init__(self, in_dim, hyper_num, n_layers=1, tau=0.5):
        super(HGNNLayer, self).__init__()
        self.hyper_num = hyper_num
        self.tau = tau
        self.n_layers = n_layers
        self.hyper_projector = nn.Linear(in_dim, hyper_num, bias=False)
        nn.init.xavier_uniform_(self.hyper_projector.weight)

    def forward(self, x):
        hyper_score = self.hyper_projector(x)
        H = F.gumbel_softmax(hyper_score, tau=self.tau, dim=1, hard=False)
        out = x
        for _ in range(self.n_layers):
            # Node -> HyperEdge (Aggregation)
            # lat: [N_hyper, Dim]
            lat = torch.mm(H.T, out)
            # HyperEdge -> Node (Distribution)
            # out: [N_nodes, Dim]
            out = torch.mm(H, lat)
        return out

class LGMRec(nn.Module):

    def __init__(self, in_dim, hidden_dim, num_layers, dropout, hyper_num=32, alpha=0.1):
        super(LGMRec, self).__init__()
        self.dropout = dropout
        self.alpha = alpha
        self.num_layers = num_layers
        self.feat_encoder = nn.Linear(in_dim, hidden_dim)

        self.convs = nn.ModuleList([LGConv() for _ in range(num_layers)])
    
        self.hgnn = HGNNLayer(hidden_dim, hyper_num=hyper_num, n_layers=1)

        self.vision_head = nn.Linear(hidden_dim, hidden_dim)
        self.text_head = nn.Linear(hidden_dim, hidden_dim)

    def reset_parameters(self):
        self.feat_encoder.reset_parameters()
        self.vision_head.reset_parameters()
        self.text_head.reset_parameters()

    def forward(self, x, edge_index, use_subgraph=False):
        x_emb = self.feat_encoder(x)
        x_emb = F.dropout(x_emb, p=self.dropout, training=self.training)
        # LightGCN: Layer 0 + Layer 1 + ... + Layer K
        embs_list = [x_emb]
        current_emb = x_emb
        
        for conv in self.convs:
            current_emb = conv(current_emb, edge_index)
            embs_list.append(current_emb)
            
        local_structure_emb = torch.stack(embs_list, dim=1).mean(dim=1)
        global_hyper_emb = self.hgnn(x_emb)
        final_emb = local_structure_emb + self.alpha * F.normalize(global_hyper_emb, p=2, dim=1)
        x_vision = F.dropout(F.relu(self.vision_head(final_emb)), p=self.dropout, training=self.training)
        x_text = F.dropout(F.relu(self.text_head(final_emb)), p=self.dropout, training=self.training)

        return final_emb, x_vision, x_text

