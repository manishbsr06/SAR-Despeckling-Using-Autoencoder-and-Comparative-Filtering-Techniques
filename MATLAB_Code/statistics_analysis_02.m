%% 02_STATISTICS_ANALYSIS
% Run after 01_validate_dataset.m. Produces patch statistics and histograms.
clear; clc; close all;
cfg = sar_config();
assert(exist(cfg.manifestFile,'file')==2, ...
    'Run 01_validate_dataset.m first.');

% Read table raw without strict header dependency (Bulletproof method)
T = readtable(cfg.manifestFile, 'FileType', 'text', 'Delimiter', ',');

% Extract columns directly by position
splits    = string(T{:, 1});
fileNames = string(T{:, 2});
noisyPaths = string(T{:, 3});
refPaths   = string(T{:, 4});

% Filter only training rows
trainIdx = (splits == "train");
n = sum(trainIdx);

noisyMean = zeros(n,1); noisyVar = zeros(n,1); noisyStd = zeros(n,1);
noisyMin  = zeros(n,1); noisyMax = zeros(n,1);
refMean   = zeros(n,1); refVar   = zeros(n,1); refStd   = zeros(n,1);
refMin    = zeros(n,1); refMax   = zeros(n,1);
fileName  = strings(n,1);

idx = 1;
for k = 1:height(T)
    if trainIdx(k)
        A = imread(char(noisyPaths(k)));
        B = imread(char(refPaths(k)));
        
        % RGB to Grayscale safety check
        if size(A, 3) == 3, A = rgb2gray(A); end
        if size(B, 3) == 3, B = rgb2gray(B); end
        
        A = double(A);
        B = double(B);
        
        fileName(idx) = fileNames(k);
        noisyMean(idx) = mean(A(:)); noisyVar(idx) = var(A(:),1);
        noisyStd(idx)  = std(A(:),1);  noisyMin(idx) = min(A(:)); noisyMax(idx) = max(A(:));
        refMean(idx)  = mean(B(:));  refVar(idx)  = var(B(:),1);
        refStd(idx)   = std(B(:),1);   refMin(idx)  = min(B(:)); refMax(idx)  = max(B(:));
        
        if mod(idx,100)==0, fprintf('Statistics: %d / %d\n', idx, n); end
        idx = idx + 1;
    end
end

% Save statistics table
S = table(fileName, noisyMean, noisyVar, noisyStd, noisyMin, noisyMax, ...
    refMean, refVar, refStd, refMin, refMax);
writetable(S, fullfile(cfg.statsDir, 'training_patch_statistics.csv'));

% Plot sample histograms using the first training pair safely
trainIndices = find(trainIdx);
sampleIdx = trainIndices(250);
A_path = char(noisyPaths(sampleIdx));
B_path = char(refPaths(sampleIdx));

A_raw = imread(A_path);
B_raw = imread(B_path);

if size(A_raw, 3) == 3, A_raw = rgb2gray(A_raw); end
if size(B_raw, 3) == 3, B_raw = rgb2gray(B_raw); end

figure('Name','SAR sample and histograms');
subplot(2,2,1);
imshow(A_raw, []); 
title('Noisy patch');

subplot(2,2,2);
imshow(B_raw, []); 
title('Reference patch');

subplot(2,2,3);
imhist(im2gray(im2uint8(mat2gray(double(A_raw))))); 
title('Noisy histogram');

subplot(2,2,4);
imhist(im2gray(im2uint8(mat2gray(double(B_raw))))); 
title('Reference histogram');

saveas(gcf, fullfile(cfg.statsDir, 'sample_histograms.png'));

figure('Name','Patch mean comparison');
plot(noisyMean,'b'); hold on; plot(refMean,'r'); grid on;
xlabel('Patch index'); ylabel('Mean pixel value');
legend('Noisy','Reference');
saveas(gcf, fullfile(cfg.statsDir, 'patch_mean_comparison.png'));

fprintf('\nStatistics saved successfully.\n');
fprintf('Average patch mean: noisy %.3f | reference %.3f\n', mean(noisyMean), mean(refMean));
fprintf('Average patch variance: noisy %.3f | reference %.3f\n', mean(noisyVar), mean(refVar));
