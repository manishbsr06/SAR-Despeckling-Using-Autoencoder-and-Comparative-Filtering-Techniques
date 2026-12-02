%% 04_TRADITIONAL_FILTERS
% Implements simple baseline versions of Lee, Kuan, Frost and median filters.
% These are educational baselines, not claims of exact reproduction of every
% published refined/adaptive variant. Evaluate outputs for edge preservation.
clear; clc; close all;
cfg = sar_config();
assert(exist(cfg.manifestFile,'file')==2,'Run script 01 first.');

% Read table raw without strict header dependency (Bulletproof method)
T = readtable(cfg.manifestFile, 'FileType', 'text', 'Delimiter', ',');
splits = string(T{:, 1});
val = T(splits == "validation", :);

% First run one validation example for visual inspection.
train = T(splits == "train", :);
A_raw = imread(char(train{250, 3}));
if size(A_raw, 3) == 3, A_raw = rgb2gray(A_raw); end % Safety check for 2D
A = im2double(A_raw);

lee = leeFilter(A,7); 
kuan = kuanFilter(A,7); 
frost = frostApprox(A,7,2.0);
med = medfilt2(A,[3 3],'symmetric');

outputs = {A,lee,kuan,frost,med};
names = {'Noisy','Lee','Kuan','Frost approximate','Median'};
figure('Name','Traditional filter sample'); tiledlayout(2,3);
for k = 1:numel(outputs)
    nexttile; imshow(outputs{k},[]); title(names{k});
end
saveas(gcf,fullfile(cfg.filterDir,'traditional_filter_sample.png'));

% Save every validation output in method-specific folders.
methodNames = {'Lee','Kuan','Frost','Median'};
for m = 1:numel(methodNames)
    outDir = fullfile(cfg.filterDir,methodNames{m});
    if ~exist(outDir,'dir'), mkdir(outDir); end
end

for i = 1:height(val)
    X_raw = imread(char(val{i, 3}));
    if size(X_raw, 3) == 3, X_raw = rgb2gray(X_raw); end % Safety check for 2D
    X = im2double(X_raw);
    
    Y = {leeFilter(X,7), kuanFilter(X,7), frostApprox(X,7,2.0), ...
         medfilt2(X,[3 3],'symmetric')};
     
    [~,base,~] = fileparts(char(val{i, 2}));
    for m = 1:4
        imwrite(im2uint8(min(max(Y{m},0),1)), ...
            fullfile(cfg.filterDir,methodNames{m},[base '.png']));
    end
    if mod(i,10) == 0
        fprintf('Filtered %d / %d validation patches\n', i, height(val));
    end
end
fprintf('Traditional filter outputs saved in %s\n', cfg.filterDir);

function F = leeFilter(I,w)
    h = ones(w,w)/(w*w); mu = imfilter(I,h,'symmetric');
    localVar = max(imfilter(I.^2,h,'symmetric')-mu.^2,0);
    noiseVar = median(localVar(:));
    gain = max(localVar-noiseVar,0)./(localVar+eps);
    F = mu + gain.*(I-mu);
end

function F = kuanFilter(I,w)
    h = ones(w,w)/(w*w); mu = imfilter(I,h,'symmetric');
    localVar = max(imfilter(I.^2,h,'symmetric')-mu.^2,0);
    cu2 = localVar./(mu.^2+eps);
    ci2 = prctile(cu2(:),20); ci2 = max(ci2,eps);
    wgt = max(0,1-ci2./(cu2+eps))./(1+ci2);
    F = mu + wgt.*(I-mu);
end

function F = frostApprox(I,w,D)
    h = ones(w,w)/(w*w); mu = imfilter(I,h,'symmetric');
    localVar = max(imfilter(I.^2,h,'symmetric')-mu.^2,0);
    cv = sqrt(localVar)./(mu+eps);
    radius = floor(w/2); [xx,yy] = meshgrid(-radius:radius,-radius:radius);
    dist = sqrt(xx.^2+yy.^2);
    F = zeros(size(I)); weightSum = zeros(size(I));
    for r = 1:w
        for c = 1:w
            spatial = exp(-D*cv*dist(r,c));
            shifted = shiftImage(I,r-radius-1,c-radius-1);
            F = F + spatial.*shifted; weightSum = weightSum + spatial;
        end
    end
    F = F./(weightSum+eps);
end

function J = shiftImage(I,dy,dx)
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
