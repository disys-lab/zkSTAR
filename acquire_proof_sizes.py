import os, re, collections, sys, csv

groups = collections.defaultdict(int)
proof_root = sys.argv[1]

def getsize_list(filetobesearched,proof_root,csvfile=None):
    if filetobesearched =="pk":
        file_pattern = r".pk"
    elif filetobesearched == "vk":
        file_pattern = r".vk"
    elif filetobesearched == "pf":
        file_pattern = r".pf"
    elif filetobesearched == "witness":
        file_pattern = r"witness_\d+\.json"
    else:
        print("filepatterntobe searched is not relevant")
        return


    for r, _, files in os.walk(proof_root,followlinks=True):
        for f in files:
            if re.search(file_pattern,f):
                full_path_string = os.path.abspath(os.path.join(r, f))
                m = re.search(rf'{proof_root}([a-zA-Z0-9_]+)/([a-zA-Z_]+)([0-9]+)/(\d+)', full_path_string)
                if m:
                    filesize = os.path.getsize(full_path_string)
                    dataset = m.group(1)
                    exp_type = m.group(2)
                    antimetric = m.group(3)
                    metric = m.group(4)
                    if exp_type == "dval_scale":
                        print(f"{dataset},{exp_type},{metric},{antimetric},{filetobesearched},{filesize}")
                        writer.writerow([dataset, exp_type, metric, antimetric, filetobesearched, filesize])
                    elif exp_type == "scale_DVAL":
                        print(f"{dataset},{exp_type},{antimetric},{metric},{filetobesearched},{filesize}")
                        writer.writerow([dataset, exp_type, metric, antimetric, filetobesearched, filesize])
                    else:
                        continue

csvfilepath = os.path.join(proof_root,"proof_file_sizes_list.csv")

csvfilehandle = open(csvfilepath, mode="w", newline="")
writer = csv.writer(csvfilehandle)
writer.writerow(["dataset","experiment_type","D","PSF","file","filesize"])
print("dataset,experiment_type,D,PSF,file,filesize,")
search_file_list = ["pk","vk","witness","pf"]
for filetobesearched in search_file_list:
    getsize_list(filetobesearched,proof_root,writer)
