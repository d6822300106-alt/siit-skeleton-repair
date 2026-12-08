import math

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
import torch.nn.functional as F

from model.regional_virtual import RegionalVirtualGenerator, load_region_spec
from model.spatial_coordination import CoordinationMetric, mean_scale_match

def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


def conv_branch_init(conv, branches):
    weight = conv.weight
    n = weight.size(0)
    k1 = weight.size(1)
    k2 = weight.size(2)
    nn.init.normal_(weight, 0, math.sqrt(2. / (n * k1 * k2 * branches)))
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def conv_init(conv):
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode='fan_out')
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        if hasattr(m, 'weight'):
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
        if hasattr(m, 'bias') and m.bias is not None and isinstance(m.bias, torch.Tensor):
            nn.init.constant_(m.bias, 0)
    elif classname.find('BatchNorm') != -1:
        if hasattr(m, 'weight') and m.weight is not None:
            m.weight.data.normal_(1.0, 0.02)
        if hasattr(m, 'bias') and m.bias is not None:
            m.bias.data.fill_(0)

class HYPERGC(nn.Module):
    def __init__(self, in_channels, out_channels, vertex_nums, virtual_num, A,
                 hyper=True, num_subset=8, rel_reduction=4,
                 use_physical=True, use_virtual=True, mode='original',
                 virtual_mode='global', region_spec=None,
                 regional_query_dim=None, relation_mode='semantic',
                 coord_lambda=0.5, relation_selection='topk',
                 semantic_distance='euclidean'):
        super(HYPERGC, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.vertex_nums = vertex_nums
        self.virtual_num = virtual_num
        self.rel_reduction = rel_reduction
        self.num_subset = num_subset
        self.hyper = hyper
        self.mode = mode
        if mode not in ('original', 'cs_only'):
            raise ValueError('Unsupported Hyper-GC mode: {}'.format(mode))
        self.use_physical = use_physical
        self.use_virtual = use_virtual
        self.virtual_mode = virtual_mode
        if virtual_mode not in ('global', 'regional'):
            raise ValueError('Unsupported virtual mode: {}'.format(virtual_mode))
        self.relation_mode = relation_mode
        if relation_mode not in ('semantic', 'coordination', 'hybrid'):
            raise ValueError('Unsupported relation mode: {}'.format(relation_mode))
        self.semantic_distance = semantic_distance
        if semantic_distance not in ('euclidean', 'cosine'):
            raise ValueError('semantic_distance must be euclidean or cosine')
        self.coord_lambda = float(coord_lambda)
        if not 0.0 <= self.coord_lambda <= 1.0:
            raise ValueError('coord_lambda must be in [0,1]')
        self.relation_selection = relation_selection
        if relation_selection not in ('topk', 'dense'):
            raise ValueError('relation_selection must be topk or dense')
        if relation_selection == 'dense' and relation_mode != 'hybrid':
            raise ValueError('Dense relation selection is reserved for hybrid mode')
        mid_in_channels = in_channels // num_subset
        mid_out_channels = out_channels // num_subset
        self.mid_in_channels = mid_in_channels
        self.mid_out_channels = mid_out_channels

        # CS-Only is a topology-free control.  Do not instantiate dead virtual,
        # physical-graph, or adaptive-hypergraph parameters in that mode.
        self.hyper_joint = None
        self.to_V = None
        self.to_W = None
        self.alpha = None
        self.softmax = None
        self.PA = None
        self.edge_importance = None
        self.regional_generator = None

        if self.mode == 'original' and self.virtual_mode == 'global':
            self.hyper_joint = nn.Parameter(
                torch.randn(1, in_channels).repeat(self.virtual_num, 1))
        elif self.mode == 'original' and self.virtual_mode == 'regional':
            if region_spec is None:
                raise ValueError('region_spec is required for regional virtual mode')
            if self.virtual_num != len(region_spec['names']):
                raise ValueError('hyper_joints must equal the number of regions')
            self.regional_generator = RegionalVirtualGenerator(
                in_channels, region_spec, regional_query_dim)

        if self.mode == 'original' and self.hyper:
            # if in_channels == 3 or in_channels == 9:
            #     self.hidden_channels = 8
            # else:
            self.hidden_channels = mid_in_channels // rel_reduction
            self.to_V = nn.Conv1d(in_channels, num_subset * self.hidden_channels, kernel_size=1, groups=num_subset)
            self.to_W = nn.Sequential(
                nn.Conv1d(in_channels, num_subset * self.hidden_channels, kernel_size=1, groups=num_subset),
                nn.LeakyReLU(),
                nn.Conv1d(num_subset * self.hidden_channels, num_subset, kernel_size=1),
                nn.Tanh()
            )
            self.alpha = nn.Parameter(torch.ones(1))
            self.softmax = nn.Softmax(dim=-1)
            self.coordination_metric = CoordinationMetric(
                num_subset, self.hidden_channels, vertex_nums)
        else:
            self.coordination_metric = None

        self.conv_d = nn.Conv2d(in_channels, out_channels, kernel_size=1, groups=num_subset)
        if self.mode == 'original':
            self.PA = nn.Parameter(torch.from_numpy(A.astype(np.float32)), requires_grad=False)
            self.edge_importance = nn.Parameter(torch.ones(A.shape))
            physical_mask = torch.zeros_like(self.PA)
            physical_mask[:, :vertex_nums, :vertex_nums] = 1
            virtual_mask = 1 - physical_mask
            # Deterministically reconstructed from num_point/A; keeping these
            # out of state_dict preserves compatibility with pre-ablation
            # official/baseline checkpoints.
            self.register_buffer('physical_mask', physical_mask,
                                 persistent=False)
            self.register_buffer('virtual_mask', virtual_mask,
                                 persistent=False)

        if in_channels != out_channels:
            self.down = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.down = lambda x: x
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        bn_init(self.bn, 1e-6)
        if self.mode == 'original' and self.hyper:
            conv_init(self.to_V)
            conv_init(self.to_W[0])
            conv_init(self.to_W[2])
        conv_init(self.conv_d)

    def hyper_norm(self, H, W):
        w = torch.diag_embed(W)
        norm_w = torch.norm(H, 1, dim=2, keepdim=True) + 1e-8
        w_ = w / norm_w

        H_w = H @ w
        norm_v = torch.norm(H_w, 1, dim=3, keepdim=True) + 1e-8
        h_ = H_w / norm_v
        A = h_ @ w_ @ H.transpose(3, 2)
        return A

    def a_norm(self, A):
        d_r = torch.norm(A, 1, dim=2, keepdim=True) + 1e-8
        return A / d_r

    def forward(self, x, return_debug=False, analysis=False):
        N, C, T, V = x.size()
        x_physical_for_coordination = x

        if self.mode == 'cs_only':
            # Grouped 1x1 convolution is exactly channel split -> independent
            # head-wise projection -> implicit channel concatenation.  No
            # virtual node, adjacency, KNN, hypergraph, or graph propagation is
            # constructed or executed on this path.
            y = self.conv_d(x)
            y = self.bn(y)
            y += self.down(x)
            y = self.relu(y)
            if return_debug:
                return y, None, {'mode': 'cs_only'}
            return y, None

        attention = None
        regional_virtual = None
        semantic_distance = None
        coordination = None
        coordination_scaled = None
        coord_scale = None
        coordination_info = None
        topk_indices_sem = None
        topk_indices = None
        H = None
        if self.virtual_mode == 'regional':
            regional_virtual, attention = self.regional_generator(x)
            x = torch.cat([x, regional_virtual], dim=-1)
            loss_representation = None
        else:
            h_x = (self.hyper_joint.T).unsqueeze(1)
            x = torch.cat([x, h_x.repeat(N, 1, T, 1)], dim=-1)
            loss_representation = self.hyper_joint
        V += self.virtual_num
        A = self.PA.to(x.device)
        A = self.edge_importance * A
        path_mask = torch.zeros_like(A)
        if self.use_physical:
            path_mask = path_mask + self.physical_mask
        if self.use_virtual:
            path_mask = path_mask + self.virtual_mask
        A = A * path_mask
        A = self.a_norm(A)

        if self.hyper:
            t_x = x.mean(2)

            v_x = self.to_V(t_x)

            dis_v_x = v_x.view(N, self.num_subset, self.hidden_channels, V)
            dis_v_x = dis_v_x.permute(0, 1, 3, 2).contiguous()
            if self.semantic_distance == 'euclidean':
                distance_x = torch.cdist(dis_v_x, dis_v_x)
            else:
                # A1 changes only the semantic metric. L2 normalization makes
                # the relation insensitive to feature magnitude, while the
                # explicit zero diagonal preserves the original unmasked-self
                # Top-K convention even for a zero descriptor.
                normalized_v_x = F.normalize(
                    dis_v_x, p=2, dim=-1, eps=1e-8)
                cosine_similarity = torch.matmul(
                    normalized_v_x, normalized_v_x.transpose(-1, -2))
                distance_x = 1.0 - cosine_similarity.clamp(-1.0, 1.0)
                diagonal = torch.eye(
                    V, dtype=torch.bool, device=distance_x.device)
                distance_x = distance_x.masked_fill(diagonal, 0.0)
            H = torch.zeros_like(distance_x)

            semantic_distance = distance_x
            if self.relation_mode != 'semantic':
                coordination_info = self.coordination_metric(
                    x_physical_for_coordination, self.to_V)
                coordination = coordination_info['coordination_distance']
                semantic_physical = semantic_distance[
                    ..., :self.vertex_nums, :self.vertex_nums]
                coordination_scaled, coord_scale = mean_scale_match(
                    semantic_physical, coordination)
                distance_x = semantic_distance.clone()
                if self.relation_mode == 'coordination':
                    physical_relation = coordination_scaled
                elif self.coord_lambda == 1.0:
                    physical_relation = semantic_physical
                else:
                    physical_relation = (
                        self.coord_lambda * semantic_physical +
                        (1.0 - self.coord_lambda) * coordination_scaled)
                # Preserve the original unmasked-self policy even for a
                # zero-motion joint, whose raw coordination distance is 1.
                diagonal = torch.eye(
                    self.vertex_nums, dtype=torch.bool, device=x.device)
                physical_relation = torch.where(
                    diagonal, semantic_physical, physical_relation)
                distance_x[..., :self.vertex_nums,
                           :self.vertex_nums] = physical_relation

            if analysis and self.relation_mode != 'semantic':
                topk_indices_sem = torch.topk(
                    semantic_distance, 9, largest=False).indices
            if self.relation_selection == 'topk':
                topk_v, topk_indices = torch.topk(
                    distance_x, 9, largest=False)
                topk_v = self.softmax(-topk_v)
                H = torch.scatter(H, 3, topk_indices, topk_v)
            else:
                # Dense no-K control: preserve the original softmax(-distance)
                # weighting, but retain every relation instead of scattering K.
                H = self.softmax(-distance_x)

            W = self.to_W(t_x)

            G = self.hyper_norm(H, W)
            alpha = self.alpha
            alpha = self.relu(alpha)
            A = A + alpha * G

        d_x = self.conv_d(x)
        d_x = d_x.view(N, self.num_subset, self.mid_out_channels, T, V)
        # When adaptive hypergraph propagation is disabled, A remains the
        # shared static topology [K,V,V].  The einsum below is deliberately
        # batch-explicit, so expose (without copying) the same topology as
        # [N,K,V,V].  Adaptive mode already produces a batched adjacency.
        if A.dim() == 3:
            A = A.unsqueeze(0).expand(N, -1, -1, -1)
        y = torch.einsum('nkuv,nkctv->nkctu', A, d_x).contiguous()
        y = y.view(N, self.out_channels, T, V)

        x = x[..., :self.vertex_nums]
        y = y[..., :self.vertex_nums]

        y = self.bn(y)
        y += self.down(x)
        y = self.relu(y)
        if return_debug:
            return y, loss_representation, {
                'virtual_mode': self.virtual_mode,
                'regional_attention': attention,
                'regional_virtual': regional_virtual,
                'region_masks': (self.regional_generator.region_mask
                                 if self.regional_generator is not None else None),
                'augmented_node_count': V,
                'cropped_node_count': y.size(-1),
                'relation_mode': self.relation_mode,
                'semantic_distance_type': self.semantic_distance,
                'relation_selection': self.relation_selection,
                'semantic_distance': (semantic_distance if analysis and self.hyper else None),
                'coordination_distance': (coordination if analysis and self.hyper else None),
                'coordination_distance_scaled': (coordination_scaled if analysis and self.hyper else None),
                'coordination_scale': (coord_scale if analysis and self.hyper else None),
                'mixed_distance': (distance_x if analysis and self.hyper else None),
                'rho_signed': (coordination_info['rho_signed']
                               if analysis and self.hyper and coordination is not None else None),
                'coordination_strength': (coordination_info['coordination_strength']
                                          if analysis and self.hyper and coordination is not None else None),
                'valid_motion': (coordination_info['valid_motion']
                                 if analysis and self.hyper and coordination is not None else None),
                'topk_indices_sem': topk_indices_sem,
                'topk_indices_used': (topk_indices if analysis and self.hyper else None),
                'incidence': (H if analysis and self.hyper else None),
            }
        return y, loss_representation


class TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1):
        super(TemporalConv, self).__init__()
        pad = (kernel_size + (kernel_size-1) * (dilation-1) - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            stride=(stride, 1),
            dilation=(dilation, 1),
            padding_mode='replicate')

        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class MultiScale_TemporalConv(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 stride=1,
                 dilations=[1,2,3,4],
                 residual=True,
                 residual_kernel_size=1):

        super().__init__()
        assert out_channels % (len(dilations) + 2) == 0, '# out channels should be multiples of # branches'

        # Multiple branches of temporal convolution
        self.num_branches = len(dilations) + 2
        branch_channels = out_channels // self.num_branches
        branch_mid_channels = out_channels - branch_channels * (self.num_branches - 1)
        if type(kernel_size) == list:
            assert len(kernel_size) == len(dilations)
        else:
            kernel_size = [kernel_size]*len(dilations)
        # Temporal Convolution branches
        self.branches = nn.ModuleList()
        for ks, dilation in zip(kernel_size, dilations):
            self.branches.append(nn.Sequential(
                    nn.Conv2d(
                        in_channels,
                        branch_channels,
                        kernel_size=1,
                        padding=0),
                    nn.BatchNorm2d(branch_channels),
                    nn.ReLU(inplace=True),
                    TemporalConv(
                        branch_channels,
                        branch_channels,
                        kernel_size=ks,
                        stride=stride,
                        dilation=dilation),
                )
            )

        # Additional Max & 1x1 branch
        self.branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, padding=0),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 1), stride=(stride, 1), padding=(1, 0)),
            nn.BatchNorm2d(branch_channels),  # 为什么还要加bn
        ))

        self.branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, padding=0, stride=(stride,1)),
            nn.BatchNorm2d(branch_channels)
        ))

        # Residual connection
        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = TemporalConv(in_channels, out_channels, kernel_size=residual_kernel_size, stride=stride)

        # initialize
        self.apply(weights_init)

    def forward(self, x):
        # Input dim: (N,C,T,V)
        res = self.residual(x)
        branch_outs = []
        for tempconv in self.branches:
            out = tempconv(x)
            branch_outs.append(out)
        out = torch.cat(branch_outs, dim=1)
        out += res
        return out


class unit_tcn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1):
        super(unit_tcn, self).__init__()
        pad = int((kernel_size - 1) / 2)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, 1), padding=(pad, 0),
                              stride=(stride, 1), padding_mode='replicate')

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x):
        x = self.bn(self.conv(x))
        return x


class TCN_GCN_unit(nn.Module):
    def __init__(self, in_channels, out_channels, num_point, hyper_joints, A,
                 stride=1, residual=True, kernel_size=5, dilations=[1, 2],
                 hyper=True, use_physical=True, use_virtual=True,
                 hypergc_mode='original', virtual_mode='global',
                 region_spec=None, regional_query_dim=None,
                 relation_mode='semantic', coord_lambda=0.5,
                 relation_selection='topk', semantic_distance='euclidean'):
        super(TCN_GCN_unit, self).__init__()
        self.gcn1 = HYPERGC(
            in_channels, out_channels, num_point, hyper_joints, A,
            hyper=hyper, use_physical=use_physical,
            use_virtual=use_virtual, mode=hypergc_mode,
            virtual_mode=virtual_mode, region_spec=region_spec,
            regional_query_dim=regional_query_dim,
            relation_mode=relation_mode, coord_lambda=coord_lambda,
            relation_selection=relation_selection,
            semantic_distance=semantic_distance)
        self.tcn1 = MultiScale_TemporalConv(out_channels, out_channels, kernel_size=kernel_size, stride=stride, dilations=dilations,
                                        residual=False)
        self.relu = nn.ReLU(inplace=True)
        if not residual:
            self.residual = lambda x: 0

        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x

        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x, return_debug=False, analysis=False):
        if return_debug:
            y, h_x, debug = self.gcn1(
                x, return_debug=True, analysis=analysis)
        else:
            y, h_x = self.gcn1(x)
        y = self.relu(self.tcn1(y) + self.residual(x))
        if return_debug:
            return y, h_x, debug
        return y, h_x


class Model(nn.Module):
    def __init__(self, num_class=60, num_point=25, num_person=2, graph=None, graph_args=dict(), in_channels=3, hyper_joints=0,
                 drop_out=0, use_physical=True, use_virtual=True,
                 use_adaptive_hypergraph=True, hypergc_mode='original',
                 virtual_mode='global', regional_config=None,
                 regional_query_dim=None, relation_mode='semantic',
                 coord_lambda=0.5, relation_selection='topk',
                 semantic_distance='euclidean'):
        super(Model, self).__init__()

        if graph is None:
            raise ValueError()
        else:
            Graph = import_class(graph)
            self.graph = Graph(hyper_joints, **graph_args)

        # A = np.stack([np.eye(num_point)] * 3, axis=0)
        A = self.graph.A
        self.num_class = num_class
        self.num_point = num_point
        self.embedding_channels = 128

        self.data_bn = nn.BatchNorm1d(num_person * self.embedding_channels * num_point)
        self.to_joint_embedding = nn.Linear(in_channels, self.embedding_channels)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_point, self.embedding_channels))
        self.tanh = nn.Tanh()

        region_spec = None
        if virtual_mode == 'regional':
            if regional_config is None:
                raise ValueError('regional_config is required for regional mode')
            graph_module = __import__(graph.rsplit('.', 1)[0],
                                      fromlist=['JOINT_NAMES'])
            joint_names = getattr(graph_module, 'JOINT_NAMES')
            if len(joint_names) != num_point:
                raise ValueError('Graph joint count does not match num_point')
            region_spec = load_region_spec(regional_config, joint_names)

        topology_args = dict(
            hyper=use_adaptive_hypergraph,
            use_physical=use_physical,
            use_virtual=use_virtual,
            hypergc_mode=hypergc_mode,
            virtual_mode=virtual_mode,
            region_spec=region_spec,
            regional_query_dim=regional_query_dim,
            relation_mode=relation_mode, coord_lambda=coord_lambda,
            relation_selection=relation_selection,
            semantic_distance=semantic_distance)
        self.hypergc_mode = hypergc_mode
        self.virtual_mode = virtual_mode
        self.relation_mode = relation_mode
        self.l1 = TCN_GCN_unit(self.embedding_channels, self.embedding_channels, num_point, hyper_joints, A, **topology_args)
        self.l2 = TCN_GCN_unit(self.embedding_channels, self.embedding_channels, num_point, hyper_joints, A, **topology_args)
        self.l3 = TCN_GCN_unit(self.embedding_channels, self.embedding_channels, num_point, hyper_joints, A, **topology_args)
        self.l4 = TCN_GCN_unit(self.embedding_channels, self.embedding_channels * 2, num_point, hyper_joints, A, stride=2, **topology_args)
        self.l5 = TCN_GCN_unit(self.embedding_channels * 2, self.embedding_channels * 2, num_point, hyper_joints, A, **topology_args)
        self.l6 = TCN_GCN_unit(self.embedding_channels * 2, self.embedding_channels * 2, num_point, hyper_joints, A, **topology_args)
        self.l7 = TCN_GCN_unit(self.embedding_channels * 2, self.embedding_channels * 2, num_point, hyper_joints, A, stride=2, **topology_args)
        self.l8 = TCN_GCN_unit(self.embedding_channels * 2, self.embedding_channels * 2, num_point, hyper_joints, A, **topology_args)
        self.l9 = TCN_GCN_unit(self.embedding_channels * 2, self.embedding_channels * 2, num_point, hyper_joints, A, **topology_args)
        self.fc = nn.Linear(self.embedding_channels * 2, self.num_class)

        # nn.init.xavier_normal_(self.to_joint_embedding.weight)
        # nn.init.normal_(self.to_joint_embedding.weight, 0, 1)
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2. / num_class))
        bn_init(self.data_bn, 1)
        if drop_out:
            self.drop_out = nn.Dropout(drop_out)
        else:
            self.drop_out = lambda x: x

    def forward(self, x, return_debug=False, analysis=False):
        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 2, 3, 1).contiguous()
        x = self.to_joint_embedding(x)
        x += self.pos_embedding[:, :self.num_point]
        x = self.tanh(x)
        x = x.permute(0, 1, 3, 4, 2).contiguous()

        x = x.view(N, M * V * self.embedding_channels, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, self.embedding_channels, T).permute(0, 1, 3, 4, 2).contiguous()

        x = x.view(N * M, self.embedding_channels, T, V)

        debug_records = []

        def apply_block(block, value):
            if return_debug:
                output, representation, debug = block(
                    value, return_debug=True, analysis=analysis)
                debug_records.append(debug)
                return output, representation
            return block(value)

        x, h_x1 = apply_block(self.l1, x)
        x1 = x
        x, h_x2 = apply_block(self.l2, x)
        x, h_x3 = apply_block(self.l3, x + x1)

        x, h_x4 = apply_block(self.l4, x)
        x4 = x
        x, h_x5 = apply_block(self.l5, x)
        x, h_x6 = apply_block(self.l6, x + x4)

        x, h_x7 = apply_block(self.l7, x)
        x7 = x
        x, h_x8 = apply_block(self.l8, x)
        x, h_x9 = apply_block(self.l9, x + x7)

        # N*M,C,T,V
        c_new = x.size(1)
        x = x.view(N, M, c_new, -1)
        x = x.mean(3).mean(1)
        x = self.drop_out(x)

        result = (self.fc(x), [h_x1, h_x2, h_x3, h_x4, h_x5,
                               h_x6, h_x7, h_x8, h_x9])
        if return_debug:
            return result + (debug_records,)
        return result


if __name__ == '__main__':
    model = Model(graph='graph.ntu_rgb_d.Graph', hyper_joints=3, graph_args={'labeling_mode':'virtual_ensemble'}).to('cuda:0')
    x = torch.randn(2, 3, 64, 25, 2).to('cuda:0')
    y = model(x)
    print()
