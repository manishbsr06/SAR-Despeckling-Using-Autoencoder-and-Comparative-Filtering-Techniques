% 01_VALIDATE_DATASET
% Run this first. It checks folder structure, image counts, dimensions,
% grayscale format, data type, and exact filename pairing.
clear; clc; close all;
cfg = sar_config();

fprintf('\nDATASET ROOT:\n%s\n', cfg.datasetRoot);
assert(exist(cfg.datasetRoot,'dir')==7, ...
    'Dataset root does not exist. Edit cfg.datasetRoot in sar_config.m');

folderPaths = cellfun(@(x) fullfile(cfg.datasetRoot,x), ...
    cfg.folderNames, 'UniformOutput', false);
for k = 1:numel(folderPaths)
    assert(exist(folderPaths{k},'dir')==7, ...
        'Missing folder: %s', folderPaths{k});
end

files = cell(1,4);
for k = 1:4
    a = [dir(fullfile(folderPaths{k},'*.tif')); ...
         dir(fullfile(folderPaths{k},'*.tiff'))];
    [~,ix] = sort({a.name}); a = a(ix);
    files{k} = a;
    fprintf('%-12s : %d TIFF files (expected %d)\n', ...
        cfg.folderNames{k},numel(a),cfg.expectedCounts(k));
    if numel(a) ~= cfg.expectedCounts(k)
        warning('%s has %d files, not %d. Check the extracted dataset.', ...
            cfg.folderNames{k},numel(a),cfg.expectedCounts(k));
    end
end

% Match by exact filename. Never pair files just by their sorted position.
trainNoisy = {files{1}.name}; trainGT = {files{2}.name};
valNoisy = {files{3}.name}; valGT = {files{4}.name};
assert(isequal(sort(trainNoisy),sort(trainGT)), ...
    'Training filenames do not match exactly between Noisy and GTruth.');
assert(isequal(sort(valNoisy),sort(valGT)), ...
    'Validation filenames do not match exactly between Noisy_val and GTruth_val.');

% Use noisy-folder ordering, then construct corresponding reference paths.
trainNoisy = sort(trainNoisy); valNoisy = sort(valNoisy);
trainNoisyPaths = fullfile(folderPaths{1},trainNoisy(:));
trainGTPaths = fullfile(folderPaths{2},trainNoisy(:));
valNoisyPaths = fullfile(folderPaths{3},valNoisy(:));
valGTPaths = fullfile(folderPaths{4},valNoisy(:));

% Validate every image header and numeric type.
allPaths = [trainNoisyPaths;trainGTPaths;valNoisyPaths;valGTPaths];
for k = 1:numel(allPaths)
    info = imfinfo(allPaths{k});
    I = imread(allPaths{k});
    
    % Agar image RGB (3-channel) hai, toh use grayscale mein convert karna
    if size(I, 3) == 3
        I = rgb2gray(I);
    end
    
    assert(ismatrix(I), 'Image is not grayscale: %s', allPaths{k});
    assert(isequal(size(I),cfg.imageSize), ...
        'Unexpected image size in %s: %s',allPaths{k},mat2str(size(I)));
    assert(isa(I,'uint8'), 'Expected uint8 image in %s; found %s', ...
        allPaths{k},class(I));
    if mod(k,200)==0, fprintf('Validated %d / %d images\n',k,numel(allPaths)); end
end

split = [repmat({'train'},numel(trainNoisyPaths),1); ...
         repmat({'validation'},numel(valNoisyPaths),1)];
noisyPath = [trainNoisyPaths;valNoisyPaths];
referencePath = [trainGTPaths;valGTPaths];
fileName = [trainNoisy(:);valNoisy(:)];
T = table(split,fileName,noisyPath,referencePath, ...
    'VariableNames',{'Split','FileName','NoisyPath','ReferencePath'});
writetable(T,cfg.manifestFile);
save(fullfile(cfg.resultsRoot,'dataset_manifest.mat'),'T');

% Display one matched example.
A = imread(trainNoisyPaths{250}); B = imread(trainGTPaths{250});
if size(A, 3) == 3, A = rgb2gray(A); end
if size(B, 3) == 3, B = rgb2gray(B); end

figure('Name','Matched training pair');
tiledlayout(1,2);
nexttile; imshow(A,[]); title('Noisy SAR input');
nexttile; imshow(B,[]); title('Multitemporal reference');

fprintf('\nVALIDATION COMPLETE. Manifest saved to:\n%s\n',cfg.manifestFile);
fprintf('Training pairs: %d | Validation pairs: %d\n', ...
    numel(trainNoisyPaths),numel(valNoisyPaths));
