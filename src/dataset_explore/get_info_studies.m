

path = "./StudiesSample/";

files = dir(fullfile(path, '*.*'));
files = files(~[files.isdir]);

len = length(files);


% columns for the info table
    Studies = strings(len, 1);
    Channels =  strings(len, 1);
    Grid = strings(len, 1);


for k = 1:len

    file = files(k).name;
    Studies(k) = file(1:2);

    data = edfinfo(path + file);

    Labels = data.SignalLabels;

    %% Extract the channels
  isEEG = startsWith(Labels, "EEG_");
EEG_labels = Labels(isEEG);

% Remove the "EEG_" part
nums = extractAfter(EEG_labels, "EEG_");

% Join into a single string
Channels(k) = strjoin(nums, ", ");

    %% Get grid

    GridLabel =Labels(find(Labels == "StimulusType") -1);
    GLlen = strlength(GridLabel);
    Grid(k) = extractBetween(GridLabel,GLlen-3,GLlen);

end


T = table(Studies, Channels, Grid);   % Create a table

% Write the table to an Excel file
writetable(T, 'data_info.xlsx');      % This will create 'data_info.xlsx' in the current folder