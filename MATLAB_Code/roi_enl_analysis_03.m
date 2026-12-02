%% ROI ENL ANALYSIS
clear; clc; close all;
cfg = sar_config();
assert(exist(cfg.manifestFile,'file')==2, ...
    'Run 01_validate_dataset.m first.');

% Read table raw without strict header dependency (Bulletproof method)
T = readtable(cfg.manifestFile, 'FileType', 'text', 'Delimiter', ',');
splits = string(T{:, 1});
train = T(splits == "train", :);

A = imread(char(train.NoisyPath{250})); 
B = imread(char(train.ReferencePath{250}));

figure('Name','Select homogeneous ROI on noisy image');
imshow(A,[]); title('Draw a homogeneous region; double-click to confirm');

h = drawrectangle('Color','y'); 
wait(h); 
pos = h.Position;

% Convert rectangle to valid integer pixel coordinates.
x1 = max(1,floor(pos(1))); y1 = max(1,floor(pos(2)));
x2 = min(size(A,2),ceil(pos(1)+pos(3)-1));
y2 = min(size(A,1),ceil(pos(2)+pos(4)-1));
assert(x2>x1 && y2>y1,'ROI is too small. Run again and select a larger ROI.');

RA = double(A(y1:y2,x1:x2)); RB = double(B(y1:y2,x1:x2));
muA = mean(RA(:)); va = var(RA(:),1); enlA = muA^2/(va+eps);
muB = mean(RB(:)); vb = var(RB(:),1); enlB = muB^2/(vb+eps);

R = table(["Noisy";"Reference"],[muA;muB],[va;vb],[enlA;enlB], ...
    'VariableNames',{'Image','Mean','Variance','ENL'});
writetable(R,fullfile(cfg.statsDir,'roi_enl_results.csv'));

fprintf('ROI ENL analysis completed successfully.\n');
fprintf('Noisy ENL: %.3f | Reference ENL: %.3f\n', enlA, enlB);
