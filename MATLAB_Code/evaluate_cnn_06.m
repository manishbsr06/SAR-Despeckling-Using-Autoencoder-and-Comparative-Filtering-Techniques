%% 06_EVALUATE_CNN
% Runs the trained network on the held-out validation patches.
clear; clc; close all;
cfg = sar_config();
assert(exist(cfg.modelFile,'file')==2,'Train the CNN using script 05 first.');
assert(exist(cfg.manifestFile,'file')==2,'Run script 01 first.');

S = load(cfg.modelFile, 'net'); 
net = S.net;

% Read table raw without strict header dependency
T = readtable(cfg.manifestFile, 'FileType', 'text', 'Delimiter', ',');
splits = string(T{:, 1});
va = T(splits == "validation", :);
tr = T(splits == "train", :);

outDir = fullfile(cfg.cnnDir, 'Predictions');
if ~exist(outDir,'dir'), mkdir(outDir); end

n = height(va);
fileName = strings(n, 1);
mseVal = zeros(n, 1);
psnrVal = zeros(n, 1);
ssimVal = zeros(n, 1);

for k = 1:n
    noisyPath = char(va{k, 3});
    refPath   = char(va{k, 4});
    fNameStr  = string(va{k, 2});

    X_raw = imread(noisyPath);
    Y_raw = imread(refPath);
    if ndims(X_raw) == 3, X_raw = rgb2gray(X_raw); end
    if ndims(Y_raw) == 3, Y_raw = rgb2gray(Y_raw); end

    X = single(X_raw) / 255;
    Y = single(Y_raw) / 255;

    P = predict(net, reshape(X, 512, 512, 1, 1));
    if isa(P, 'dlarray')
        P = extractdata(P);
    end
    P = squeeze(gather(P));
    P = min(max(P, 0), 1);

    mseVal(k) = mean((P(:) - Y(:)).^2);
    if mseVal(k) == 0
        psnrVal(k) = Inf;
    else
        psnrVal(k) = 10 * log10(1 / mseVal(k));
    end

    % SSIM is computed on uint8 images to use the full 0..255 intensity range.
    ssimVal(k) = ssim(im2uint8(P), im2uint8(Y));

    [~, base, ~] = fileparts(char(fNameStr));
    imwrite(im2uint8(P), fullfile(outDir, [base '_CNN.png']));
    fileName(k) = fNameStr;

    if k == 1
        X250_raw = imread(char(tr{250, 3}));
        Y250_raw = imread(char(tr{250, 4}));
        if ndims(X250_raw) == 3, X250_raw = rgb2gray(X250_raw); end
        if ndims(Y250_raw) == 3, Y250_raw = rgb2gray(Y250_raw); end

        X250 = single(X250_raw) / 255;
        Y250 = single(Y250_raw) / 255;
        P250 = predict(net, reshape(X250, 512, 512, 1, 1));
        if isa(P250, 'dlarray')
            P250 = extractdata(P250);
        end
        P250 = squeeze(gather(P250));
        P250 = min(max(P250, 0), 1);

        figure('Name', 'CNN result - Sample #250'); tiledlayout(1, 3);
        nexttile; imshow(X250, []); title('Noisy input (#250)');
        nexttile; imshow(Y250, []); title('Reference (#250)');
        nexttile; imshow(P250, []); title('CNN output (#250)');
        saveas(gcf, fullfile(cfg.cnnDir, 'cnn_first_validation_example.png'));
    end

    if mod(k, 10) == 0
        fprintf('CNN validation: %d / %d\n', k, n);
    end
end

R = table(fileName, mseVal, psnrVal, ssimVal);
writetable(R, fullfile(cfg.cnnDir, 'cnn_validation_metrics.csv'));
fprintf('Mean validation MSE %.6f | PSNR %.3f dB | SSIM %.4f\n', ...
    mean(mseVal), mean(psnrVal), mean(ssimVal));
