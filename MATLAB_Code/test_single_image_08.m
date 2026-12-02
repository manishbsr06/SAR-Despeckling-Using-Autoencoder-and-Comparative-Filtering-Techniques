%% 08_TEST_SINGLE_IMAGE
% Runs trained CNN and traditional filters on ANY custom user-selected SAR image.
clear; clc; close all;
cfg = sar_config();
assert(exist(cfg.modelFile, 'file') == 2, 'Train the CNN using script 05 first.');

% 1. Load the pre-trained CNN model
S = load(cfg.modelFile, 'net');
net = S.net;

% 2. Let the user pick any custom image from their computer
[file, path] = uigetfile({'*.png;*.jpg;*.jpeg;*.tif;*.tiff', 'SAR Image Files (*.png, *.jpg, *.tif)'}, ...
    'Select a Noisy SAR Image to Despeckle');
if isequal(file, 0)
    disp('Image selection cancelled.');
    return;
end
imgPath = fullfile(path, file);
fprintf('Processing custom image: %s\n', imgPath);

% 3. Read and preprocess image (Grayscale + Resize to 512x512 for CNN)
I_raw = imread(imgPath);
if ndims(I_raw) == 3
    I_raw = rgb2gray(I_raw);
end
origSize = size(I_raw);
X = im2double(imresize(I_raw, [512 512]));

% 4. Apply Traditional Filters
out_Lee    = leeLocal(X, 7);
out_Kuan   = kuanLocal(X, 7);
out_Frost  = frostLocal(X, 7, 2);
out_Median = medfilt2(X, [3 3], 'symmetric');

% 5. Apply Trained CNN Autoencoder
P = predict(net, reshape(single(X), 512, 512, 1, 1));
if isa(P, 'dlarray')
    P = extractdata(P);
end
out_CNN = min(max(double(squeeze(gather(P))), 0), 1);

% 6. Save results in a dedicated folder
outDir = fullfile(cfg.cnnDir, 'Custom_Test_Results');
if ~exist(outDir, 'dir'), mkdir(outDir); end
[~, baseName, ~] = fileparts(file);

% Resize back to original dimensions before saving if needed
imwrite(im2uint8(imresize(out_CNN, origSize)), fullfile(outDir, [baseName '_CNN_Despeckled.png']));
imwrite(im2uint8(imresize(out_Frost, origSize)), fullfile(outDir, [baseName '_Frost.png']));
imwrite(im2uint8(imresize(out_Kuan, origSize)), fullfile(outDir, [baseName '_Kuan.png']));

% 7. Visual Side-by-Side Comparison
figure('Name', ['SAR Despeckling Comparison - ' file], 'Position', [100 100 1200 700]);
tiledlayout(2, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile; imshow(X, []);          title('Original Noisy Input');
nexttile; imshow(out_Lee, []);    title('Lee Filter (7x7)');
nexttile; imshow(out_Kuan, []);   title('Kuan Filter (7x7)');
nexttile; imshow(out_Frost, []);  title('Frost Filter (7x7)');
nexttile; imshow(out_Median, []); title('Median Filter (3x3)');
nexttile; imshow(out_CNN, []);    title('Trained CNN Output');

saveas(gcf, fullfile(outDir, [baseName '_Comparison_Grid.png']));
fprintf('Done! Despeckled outputs and grid saved to:\n%s\n', outDir);

%% --- Helper Functions for Traditional Filters ---
function F = leeLocal(I, w)
    h = ones(w,w)/(w*w); mu = imfilter(I,h,'symmetric');
    v = max(imfilter(I.^2,h,'symmetric')-mu.^2,0);
    nv = median(v(:)); g = max(v-nv,0)./(v+eps);
    F = mu + g.*(I-mu);
end

function F = kuanLocal(I, w)
    h = ones(w,w)/(w*w); mu = imfilter(I,h,'symmetric');
    v = max(imfilter(I.^2,h,'symmetric')-mu.^2,0);
    cv2 = v./(mu.^2+eps); ci2 = max(prctile(cv2(:),20),eps);
    g = max(0,1-ci2./(cv2+eps))./(1+ci2);
    F = mu + g.*(I-mu);
end

function F = frostLocal(I, w, D)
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

function J = shiftReplicate(I, dy, dx)
    J = imtranslate(I,[dx dy],'OutputView','same','FillValues',0);
    if dy > 0, J(1:dy,:) = repmat(I(1,:),dy,1); elseif dy < 0, J(end+dy+1:end,:) = repmat(I(end,:),-dy,1); end
    if dx > 0, J(:,1:dx) = repmat(I(:,1),1,dx); elseif dx < 0, J(:,end+dx+1:end) = repmat(I(:,end),1,-dx); end
end