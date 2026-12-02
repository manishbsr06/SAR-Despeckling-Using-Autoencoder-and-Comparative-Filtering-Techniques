%% 05_TRAIN_CNN_AUTOENCODER
% Supervised image-to-image CNN training using noisy -> multitemporal reference.
% Requires Deep Learning Toolbox and Image Processing Toolbox.
clear; clc; close all;
cfg = sar_config();
assert(exist(cfg.manifestFile,'file')==2, ...
    'Run 01_validate_dataset.m before training.');

% Read table raw without strict header dependency (Bulletproof method)
T = readtable(cfg.manifestFile, 'FileType', 'text', 'Delimiter', ',');
splits = string(T{:, 1});
tr = T(splits == "train", :); 
va = T(splits == "validation", :);

% Build paired datastores. The two file lists are matched in the manifest.
imdsX = imageDatastore(tr{:, 3}, 'ReadFcn', @readGrayImage); % Column 3 is NoisyPath
imdsY = imageDatastore(tr{:, 4}, 'ReadFcn', @readGrayImage); % Column 4 is ReferencePath
dsTrain = combine(imdsX, imdsY);
dsTrain = transform(dsTrain, @pairToRegressionTable);

imdsXV = imageDatastore(va{:, 3}, 'ReadFcn', @readGrayImage);
imdsYV = imageDatastore(va{:, 4}, 'ReadFcn', @readGrayImage);
dsVal = combine(imdsXV, imdsYV);
dsVal = transform(dsVal, @pairToRegressionTable);

% Autoencoder-inspired architecture: 512 -> 256 -> 128 -> 256 -> 512.
layers = [
    imageInputLayer([512 512 1], Normalization='none', Name='input')
    convolution2dLayer(3, 32, Padding='same', Name='enc_conv1')
    reluLayer(Name='enc_relu1')
    maxPooling2dLayer(2, Stride=2, Name='pool1')
    convolution2dLayer(3, 32, Padding='same', Name='enc_conv2')
    reluLayer(Name='enc_relu2')
    maxPooling2dLayer(2, Stride=2, Name='pool2')
    transposedConv2dLayer(2, 32, Stride=2, Cropping='same', Name='dec_up1')
    reluLayer(Name='dec_relu1')
    transposedConv2dLayer(2, 32, Stride=2, Cropping='same', Name='dec_up2')
    reluLayer(Name='dec_relu2')
    convolution2dLayer(3, 1, Padding='same', Name='output_conv')
    regressionLayer(Name='regression_output')];

miniBatchSize = 2; maxEpochs = 20;
options = trainingOptions('adam', ...
    MaxEpochs=maxEpochs, ...
    MiniBatchSize=miniBatchSize, ...
    InitialLearnRate=1e-4, ...
    Shuffle='every-epoch', ...
    ValidationData=dsVal, ...
    ValidationFrequency=max(1, floor(height(tr)/miniBatchSize)), ...
    Verbose=true, ...
    Plots='training-progress', ...
    ExecutionEnvironment='auto');

fprintf('Training pairs: %d | Validation pairs: %d\n', height(tr), height(va));
fprintf('Starting CNN training. Keep MATLAB open until training completes.\n');
[net, info] = trainNetwork(dsTrain, layers, options);
save(cfg.modelFile, 'net', 'info', 'layers', 'options', '-v7.3');
fprintf('Trained network saved to:\n%s\n', cfg.modelFile);

function I = readGrayImage(filename)
    I = imread(filename);
    if ndims(I) == 3, I = rgb2gray(I); end
end

function out = pairToRegressionTable(data)
    if istable(data)
        X = data{1,1}; Y = data{1,2};
    else
        X = data{1}; Y = data{2};
    end
    X = single(X)/255; Y = single(Y)/255;
    out = table({X}, {Y}, 'VariableNames', {'Input', 'Response'});
end