%% chahzi_zstack.m
% 给定 (x, y) 和一个深度范围，输出该范围内每 0.05 m 一张的重构光斑（PSF）。
%
% 插值逻辑与 chahzi .m 的 predict_psf 完全一致:
%   面内 16 点 tricube 加权局部线性（3x3 加权最小二乘取截距）
%   + 纵向 num_planes 层二次拟合。
%
% 唯一的结构改动（结果不变、但快 nz 倍）:
%   每个平面在 (x,y) 的 score 只跟平面有关、跟 z 无关,
%   所以对"所有平面"先算一次, 再对每个 z 只做纵向二次拟合。
%   原写法是每个 z 都把 4 个平面重算一遍（151 个 z -> 604 次 knnsearch）。
%
% 直接改 query_xy / z_start / z_end / dz 即可。

clear; clc;

%% ==================== 配置 ====================
model_file = 'D:\0915标定(100帧平均)\pca_3d\pca3d_model.mat';

query_xy   = [2748, 1836];      % 查询横向位置 [x y]
z_start    = 1.5;               % 深度范围起点 (m)
z_end      = 9.0;               % 深度范围终点 (m)
dz         = 0.05;              % 间隔 (m)
num_planes = 4;                 % 纵向参与拟合的层数
Knn        = 16;                % 面内近邻数
z_extrap   = 'quad';            % 'quad'=与 predict_psf 一致(始终二次) | 'linear'=超范围改线性

show_montage = true;            % 是否画一张多深度拼图
save_file    = '';              % 非空则把结果存成 .mat（例如 'D:\...\psf_stack.mat'）

%% ==================== 载入模型 ====================
S = load(model_file);  model = S.model;
zp  = double([model.planes.z]);
npl = numel(zp);
psz = model.patch_size;

z_list = (z_start:dz:z_end)';
nz     = numel(z_list);

fprintf('模型: %d 个平面 (z %.3f–%.3f), P=%d, patch=%dx%d\n', ...
    npl, min(zp), max(zp), model.P, psz, psz);
fprintf('输出: %d 个深度, %.2f–%.2f m, 步长 %.3f m\n', nz, z_start, z_end, dz);

if z_start < min(zp) || z_end > max(zp)
    fprintf(2, '警告: 查询范围超出标定范围 %.2f–%.2f m，超出部分是外插。\n', min(zp), max(zp));
end

%% ==================== 第一步：每个平面在 (x,y) 的 score（与 z 无关）====================
x = double(query_xy(1));
y = double(query_xy(2));

Splane = nan(npl, model.P);
good   = false(npl, 1);
tic;
for k = 1:npl
    [sk, ok] = plane_score_at(model.planes(k), x, y, Knn);
    if ok
        Splane(k, :) = sk;
        good(k) = true;
    end
end
fprintf('每平面插值: %d 个平面, 用时 %.3f s（原写法需 %d 次）\n', ...
    npl, toc, nz * min(num_planes, npl));

if sum(good) < 2
    error('可用平面少于 2 个，无法纵向拟合');
end

%% ==================== 第二步：逐深度做纵向二次拟合 + 重构 ====================
psf_stack = zeros(psz, psz, nz, 'single');
meta = struct('z', z_list, 'extrap', false(nz,1), 'nplanes', zeros(nz,1), ...
              'gamax', zeros(nz,1), 'ok', false(nz,1));

for iz = 1:nz
    z = z_list(iz);
    [~, ord] = sort(abs(zp(:)' - z));
    ord = ord(1:min(num_planes, npl));
    ord = ord(good(ord));                     % 丢掉样本不足的平面
    if numel(ord) < 2
        meta.gamax(iz) = Inf;
        continue;
    end

    zk = zp(ord)';
    Ss = Splane(ord, :);
    meta.nplanes(iz) = numel(zk);
    meta.extrap(iz)  = (z < min(zp)) || (z > max(zp));

    if (meta.extrap(iz) && strcmpi(z_extrap, 'linear')) || numel(zk) < 3
        % 线性（外插安全模式 / 平面不足 3 层）
        if numel(zk) == 1
            gg = 1;  s = Ss;
        else
            t  = (z - zk(1)) / max(zk(2) - zk(1), eps);
            gg = [1-t, t];
            s  = gg(1) * Ss(1,:) + gg(2) * Ss(2,:);
        end
        meta.gamax(iz) = max(abs(gg));
    else
        % 二次（与 predict_psf 一致）
        hh = max(max(zk) - min(zk), 1e-6) / 2;
        t  = (zk - z) / hh;
        if numel(zk) >= 3
            Z = [ones(numel(zk),1), t, t.^2];
            e1 = [1; 0; 0];
        else
            Z = [ones(numel(zk),1), t];
            e1 = [1; 0];
        end
        g  = (Z * ((Z'*Z) \ e1))';            % 1 x n
        s  = g * Ss;                          % 1 x P
        meta.gamax(iz) = max(abs(g));
    end

    % 反变换 + 归一化 + 成形
    p = double(model.mu) + double(s) * double(model.coeff)';
    p = max(p, 0);
    if sum(p) > 0
        p = p / sum(p);
    end
    psf_stack(:, :, iz) = single(reshape(p, psz, psz));
    meta.ok(iz) = true;
end

%% ==================== 结果与检查 ====================
bad = ~meta.ok | meta.gamax > 10;
if any(bad)
    fprintf(2, '注意: %d 个深度出现 |γ|>10 或平面不足（外插放大），这些光斑不可信。\n', sum(bad));
    fprintf(2, '      首个异常深度 z = %.2f, |γ|max = %.1f\n', ...
        z_list(find(bad,1)), meta.gamax(find(bad,1)));
end

fprintf('\n深度(m)   |γ|max   光斑峰值   光斑质心x,y\n');
show = unique(round(linspace(1, nz, min(nz,8))));
for iz = show
    im = double(psf_stack(:,:,iz));
    [mx, k] = max(im(:));
    [r, c] = ind2sub([psz psz], k);
    fprintf('%7.2f  %8.1f   %8.4f   (%.1f, %.1f)\n', ...
        z_list(iz), meta.gamax(iz), mx, c, r);
end

% 每个光斑的总能量（应为 1）
en = squeeze(sum(sum(double(psf_stack), 1), 2));
fprintf('\n能量检查: min %.6f, max %.6f（应恒为 1）\n', min(en), max(en));

if ~isempty(save_file)
    save(save_file, 'psf_stack', 'z_list', 'meta', 'x', 'y', '-v7.3');
    fprintf('已保存: %s（%d x %d x %d single）\n', save_file, psz, psz, nz);
end

%% ==================== 多深度拼图 ====================
if show_montage
    pick = unique(round(linspace(1, nz, min(nz, 12))));
    n = numel(pick);  ncol = min(6, n);  nrow = ceil(n / ncol);
    figure('Name', sprintf('PSF z-stack @ (%.0f, %.0f)', x, y));
    for i = 1:n
        subplot(nrow, ncol, i);
        imagesc(psf_stack(:,:,pick(i)));  axis image off;
        title(sprintf('z=%.2f', z_list(pick(i))), 'FontSize', 8);
        if meta.gamax(pick(i)) > 10
            text(1, 2, '外插', 'Color', 'r', 'FontSize', 8);
        end
    end
    colormap gray;
end

%% ==================== 局部函数 ====================
function [s, ok] = plane_score_at(pl, x, y, K)
% 单个平面在 (x,y) 处的 tricube 加权局部线性截距（与 predict_psf 逐字相同）
K = min(K, numel(pl.X));
if K < 3
    s = zeros(1, 0);  ok = false;  return;
end
XY = [double(pl.X(:)), double(pl.Y(:))];
[idx, d] = knnsearch(XY, [x, y], 'K', K);
dx  = XY(idx,1) - x;
dy  = XY(idx,2) - y;
p   = max(double(pl.pitch), 1);
A   = [ones(K, 1), dx / p, dy / p];
w   = (1 - min(d(:) / (2 * p), 1).^3).^3 + 1e-3;
beta = (A' * (w .* A)) \ (A' * (w .* double(pl.S(idx, :))));
s  = beta(1, :);
ok = true;
end
