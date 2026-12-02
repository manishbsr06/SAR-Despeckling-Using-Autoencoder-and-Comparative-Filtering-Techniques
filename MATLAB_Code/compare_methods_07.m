%% 07_COMPARE_METHODS
% Calculates reference-based MSE, PSNR, SSIM for noisy, classical filters,
% and CNN. ENL is NOT computed automatically because it needs a defensible
% homogeneous ROI; use script 03 and identical ROI coordinates for that.
clear; clc; close all;
cfg = sar_config();
assert(exist(cfg.manifestFile,'file')==2,'Run script 01 first.');
assert(exist(cfg.modelFile,'file')==2,'Train CNN using script 05 first.');

if ~exist(cfg.comparisonDir, 'dir')
    mkdir(cfg.comparisonDir);
end

S = load(cfg.modelFile, 'net'); 
net = S.net;

% Read table raw without strict header dependency
T = readtable(cfg.manifestFile, 'FileType', 'text', 'Delimiter', ',');
splits = string(T{:, 1});
va = T(splits == "validation", :);
tr = T(splits == "train", :);

methods = {'Noisy', 'Lee', 'Kuan', 'Frost', 'Median', 'CNN'};
rows = height(va) * numel(methods);
fileName = strings(rows, 1);
method = strings(rows, 1);
MSE = zeros(rows, 1);
PSNR = zeros(rows, 1);
SSIM = zeros(rows, 1);
q = 0;

for i = 1:height(va)
    noisyPath = char(va{i, 3});
    refPath   = char(va{i, 4});
    fNameStr  = string(va{i, 2});

    X_raw = imread(noisyPath);
    Y_raw = imread(refPath);
    if ndims(X_raw) == 3, X_raw = rgb2gray(X_raw); end
    if ndims(Y_raw) == 3, Y_raw = rgb2gray(Y_raw); end

    X = im2double(X_raw);
    Y = im2double(Y_raw);

    outputs = {X, leeLocal(X,7), kuanLocal(X,7), frostLocal(X,7,2), ...
        medfilt2(X,[3 3],'symmetric')};

    P = predict(net, reshape(single(X), 512, 512, 1, 1));
    if isa(P, 'dlarray')
        P = extractdata(P);
    end
    P = squeeze(gather(P));
    outputs{6} = min(max(double(P), 0), 1);

    for m = 1:numel(methods)
        q = q + 1;
        Z = min(max(outputs{m}, 0), 1);
        e = mean((Z(:) - Y(:)).^2);
        fileName(q) = fNameStr;
        method(q) = string(methods{m});
        MSE(q) = e;
        if e == 0
            PSNR(q) = Inf;
        else
            PSNR(q) = 10 * log10(1 / e);
        end
        SSIM(q) = ssim(im2uint8(Z), im2uint8(Y));
    end

    if mod(i, 10) == 0
        fprintf('Comparison: %d / %d\n', i, height(va));
    end
end

R = table(fileName, method, MSE, PSNR, SSIM);
writetable(R, fullfile(cfg.comparisonDir, 'all_validation_metrics.csv'));

% Mean and standard deviation across validation patches.
meanM = zeros(numel(methods), 1); meanP = meanM; meanS = meanM;
stdM = meanM; stdP = meanM; stdS = meanM;
for m = 1:numel(methods)
    z = R.method == methods{m};
    meanM(m) = mean(R.MSE(z));  meanP(m) = mean(R.PSNR(z));  meanS(m) = mean(R.SSIM(z));
    stdM(m)  = std(R.MSE(z));   stdP(m)  = std(R.PSNR(z));   stdS(m)  = std(R.SSIM(z));
end

Summary = table(string(methods(:)), meanM, stdM, meanP, stdP, meanS, stdS, ...
    'VariableNames', {'Method','MeanMSE','StdMSE','MeanPSNR_dB','StdPSNR_dB','MeanSSIM','StdSSIM'});
writetable(Summary, fullfile(cfg.comparisonDir, 'method_summary.csv'));
disp(Summary);

% Sample #250 visual comparison from train split
X250_raw = imread(char(tr{250, 3}));
Y250_raw = imread(char(tr{250, 4}));
if ndims(X250_raw) == 3, X250_raw = rgb2gray(X250_raw); end
if ndims(Y250_raw) == 3, Y250_raw = rgb2gray(Y250_raw); end

X250 = im2double(X250_raw);
Y250 = im2double(Y250_raw);

P250 = predict(net, reshape(single(X250), 512, 512, 1, 1));
if isa(P250, 'dlarray')
    P250 = extractdata(P250);
end
P250 = min(max(double(squeeze(gather(P250))), 0), 1);

imgs250 = {X250, leeLocal(X250,7), kuanLocal(X250,7), ...
    frostLocal(X250,7,2), medfilt2(X250,[3 3],'symmetric'), P250, Y250};
titles250 = {'Noisy (#250)','Lee','Kuan','Frost','Median','CNN','Reference'};

figure('Name','Comparison - Sample #250'); tiledlayout(2,4);
for k = 1:numel(imgs250)
    nexttile; imshow(imgs250{k},[]); title(titles250{k});
end
saveas(gcf, fullfile(cfg.comparisonDir, 'comparison_sample_250.png'));

function F = leeLocal(I,w)
    h = ones(w,w)/(w*w); mu = imfilter(I,h,'symmetric');
    v = max(imfilter(I.^2,h,'symmetric')-mu.^2,0);
    nv = median(v(:)); g = max(v-nv,0)./(v+eps);
    F = mu + g.*(I-mu);
end

function F = kuanLocal(I,w)
    h = ones(w,w)/(w*w); mu = imfilter(I,h,'symmetric');
    v = max(imfilter(I.^2,h,'symmetric')-mu.^2,0);
    cv2 = v./(mu.^2+eps); ci2 = max(prctile(cv2(:),20),eps);
    g = max(0,1-ci2./(cu2_safe(cv2)+eps))./(1+ci2);
    F = mu + g.*(I-mu);
end

function out = cu2_safe(val)
    out = val;
end

function F = frostLocal(I,w,D)
    h = ones(w,w)/(w*w); mu = imfilter(I,h,'symmetric');
    v = max(imfilter(I.^2,h,'symmetric')-mu.^2,0);
    cv = sqrt(v)./(mu+eps);
    r = floor(w/2); [xx,yy] = meshgrid(-r:r,-r:r);
    d = sqrt(xx.^2+yy.^2);
    F = zeros(size(I)); W = zeros(size(I));
    for a = 1:w
        for b = 1:w
            sh = shiftReplicate(I,a-r-1,b-r-1);
            wt = exp(-D*cv*d(a,b));
            F = F + wt.*sh; W = W + wt;
        end
    end
    F = F./(W+eps);
end

function J = shiftReplicate(I,dy,dx)
    J = imtranslate(I,[dx dy],'OutputView','same','FillValues',0);
    if dy > 0
        J(1:dy,:) = repmat(I(1,:),dy,1);
    elseif dy < 0
        J(end+dy+1:end,:) = repmat(I(end,:),-dy,1);
    end
    if dx > 0
        J(:,1:dx) = repmat(I(:,1),1,dx);
    elseif dx < 0
        J(:,end+dx+1:end) = repmat(I(:,end),1,-dx);
    end
end
