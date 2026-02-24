% Playground to explore dataset <https://physionet.org/content/bigp3bci>

dataset_dir = "../data/";

Studies = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S1", "S2"];

%Study = "A";

%Subject = -1; % depends on numel of dir

%Sesion = 1; % Change if applicable -- depends on numel of dir









mode = "Train"; % Train or Test

condition = "CB"; % 

f = @data_handler;




% Open all
for study = 1:length(Studies)
    study_str = "Study" + Studies[study];
    len_study = length(dir(dataset_dir + study_str + "/"));
    
    for subject = 1:len_study
        subject_str = study_str + "/" + sprintf("%s_%02d", Studies[study], subject);
        len_subject = length(dir(dataset_dir + subject_str + "/"));
        
        for session = 1:len_subject
            session_str = subject_str + "/" + sprintf("%SE%03d/%s/%s", session, mode, condition);
            len_session = length(dir(dataset_dir + session_str + "/"));

            for i = 1:len_session
                file = dataset_dir + session_str + sprintf("/%s_%02d_SE%03d_%s_%s%02d.edf", ...
                                                                        Studies[study],
                                                                        subject,
                                                                        session,
                                                                        condition,
                                                                        mode,
                                                                        i);

                data = edfread(file);

                f(data);
                fprintf("Press any key to continue...\n");
                pause();
            end
            fprintf("End of %s\n", session_str);

        end        
        fprintf("End of %s\n", subject_str);

    end
    fprintf("End of %s\n", study_str);
end