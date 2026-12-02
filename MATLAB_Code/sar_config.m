function cfg = sar_config()
% SAR_CONFIG Central configuration for the SAR despeckling project.
% Edit datasetRoot if your four dataset folders are stored elsewhere.

thisFile = mfilename('fullpath');
codeDir = fileparts(thisFile);
cfg.projectRoot = fileparts(codeDir);
cfg.datasetRoot = fullfile(cfg.projectRoot, 'Dataset');

% If your extracted data is inside Dataset/Main folder, use this instead:
% cfg.datasetRoot = fullfile(cfg.projectRoot, 'Dataset', 'Main folder');

cfg.folderNames = {'Noisy','GTruth','Noisy_val','GTruth_val'};
cfg.expectedCounts = [1500 1500 100 100];
cfg.imageSize = [512 512];
cfg.resultsRoot = fullfile(cfg.projectRoot, 'Results');
cfg.statsDir = fullfile(cfg.resultsRoot, 'Statistics');
cfg.filterDir = fullfile(cfg.resultsRoot, 'Traditional_Filters');
cfg.cnnDir = fullfile(cfg.resultsRoot, 'CNN');
cfg.comparisonDir = fullfile(cfg.resultsRoot, 'Comparisons');
cfg.modelDir = fullfile(cfg.projectRoot, 'Trained_Model');
cfg.manifestFile = fullfile(cfg.resultsRoot, 'dataset_manifest.csv');
cfg.modelFile = fullfile(cfg.modelDir, 'sar_autoencoder_mse.mat');

folders = {cfg.resultsRoot,cfg.statsDir,cfg.filterDir,cfg.cnnDir, ...
    cfg.comparisonDir,cfg.modelDir};
for k = 1:numel(folders)
    if ~exist(folders{k}, 'dir')
        mkdir(folders{k});
    end
end
end
