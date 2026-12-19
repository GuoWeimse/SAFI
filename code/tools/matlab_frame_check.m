% 精确帧定位（简化版）
cd('E:\SAFI\data\2026-09-16\pd-tio2\pbs2');

load('XYZ_all_combo.mat');
seg0 = XYZ_all_combo{1, 1};
ev1 = seg0(seg0(:,12) == 1, :);
n_ev = size(ev1, 1);
fprintf('MATLAB 帧 1: %d 事件\n', n_ev);
fprintf('前 3 个事件 (x_px, y_px, intensity):\n');
for k = 1:min(3, n_ev)
    fprintf('  (%.1f, %.1f) I=%.0f\n', ev1(k,1), ev1(k,2), ev1(k,15));
end

D = dir('*.tif');
names = sort({D.name});
fprintf('TIFF 文件数: %d\n', length(names));

% 检查帧 1、1001、2001 的带通图上，MATLAB 事件位置的值
for tiff_idx = [1, 501, 1001, 1002, 2001]
    if tiff_idx > length(names)
        continue;
    end
    im = double(imread(names{tiff_idx}));
    h = fspecial('gaussian', 11, 100/106.4);
    im_s = imfilter(im, h, 'replicate');
    bk = imfilter(im_s, ones(15,15)/225, 'replicate');
    im_bk = im - bk;

    fprintf('\nTIFF 帧 %d:\n', tiff_idx);
    for k = 1:min(5, n_ev)
        col = max(1, min(512, round(ev1(k,1))));
        row = max(1, min(512, round(ev1(k,2))));
        fprintf('  事件 %d (%d,%d): 带通=%.0f', k, col, row, im_bk(row, col));
        % 局部 5x5 patch 最大值
        r0 = max(1, row-2); r1 = min(512, row+2);
        c0 = max(1, col-2); c1 = min(512, col+2);
        patch = im_bk(r0:r1, c0:c1);
        fprintf('  patch_max=%.0f  is_local_max=%d\n', ...
            max(patch(:)), double(im_bk(row,col) >= max(patch(:)) - 5));
    end
end
