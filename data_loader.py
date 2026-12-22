import numpy as np
import os
import scipy.io
import pickle

import torch
import torchvision.transforms as transforms
from util import common_elements, TwoCropTransform
import torch.utils.data as data


class paderborn_machine(data.Dataset):
    # https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter/data-sets-and-download
    # The dataset consists of 32 classes of health or damaged types (see self.class_names)
    # Each condition is measured under 4 conditions (see self.measure_conditions)

    #  Properly extracts the vibration signal from the MATLAB structure of Paderborn.
    #  The usual structure is: mat['FileName'][0,0]['Y'][0,0]['Data']
    #  current 1 data_array[0,0]['Y'][0,1]["Data"]
    #  current 2 data_array[0,0]['Y'][0,2]["Data"]
    #  vibration data_array[0,0]['Y'][0,6]["Data"]
    # TODO check the data length and frequency
    def __init__(self, root="../datasets/", train=True, transform=None, target_transform=None,
                 split_mode="window", win_len=0, step=100, classes=list(range(32)),
                 seperate_conditions="all",  signal_name="vibration", labels_dict=None):
        self.class_names = ['K001', 'K002', 'K003', 'K004', 'K005', 'K006',
                            'KA01', 'KA03', 'KA04', 'KA05', 'KA06', 'KA07',
                            'KA08', 'KA09', 'KA15', 'KA16', 'KA22', 'KA30',
                            'KB23', 'KB24', 'KB27', 'KI01', 'KI03', 'KI04',
                            'KI05', 'KI07', 'KI08', 'KI14', 'KI16', 'KI17', 'KI18', 'KI21']
        self.measure_conditions = ["N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
        self.class_dict = {n: i for i, n in enumerate(self.class_names)}
        self.data = {n: {"N15_M07_F10": {"current1": [], "current2": [], "vibration": [], "label": i},
                         "N09_M07_F10": {"current1": [], "current2": [], "vibration": [], "label": i},
                         "N15_M01_F10": {"current1": [], "current2": [], "vibration": [], "label": i},
                         "N15_M07_F04": {"current1": [], "current2": [], "vibration": [], "label": i},}
                     for i, n in enumerate(self.class_names)}

        if train:
            self.root = os.path.join(root, "paderborn/train")
        else:
            self.root = os.path.join(root, "paderborn/test")
        self.transform = transform
        self.target_transform = target_transform
        self.win_len = win_len
        self.step = step
        self.classes = classes
        self.signal_name = signal_name

        self.data_list = os.listdir(self.root)
        self.data_names = [s.split(".")[0] for s in self.data_list]
        self.labels_dict = labels_dict

        # load and save the data in dict with the class names
        self.load_data()

        if split_mode == "window":
            self.split_data_window()

        self.output_seqs = []
        self.output_labels = []
        for class_name, class_index in self.class_dict.items():
            if class_index not in self.classes:
                continue
            class_data = self.data[class_name]
            class_label = self.data[class_name]
            if "all" in seperate_conditions:
                for cn in self.measure_conditions:
                    condition_data = class_data[cn][self.signal_name]
                    condition_label = class_label[cn]["label"]
                    self.output_seqs.extend(condition_data)
                    self.output_labels.extend([condition_label] * len(condition_data))
            else:
                # extract the required data into class_data and class_label (1D list)
                class_data = class_data[seperate_conditions][self.signal_name]
                class_label = class_label[seperate_conditions]["label"]
                self.output_seqs.extend(class_data)
                self.output_labels.extend([class_label] * len(class_data))

    def load_data(self):

        for d in self.data_list:
            files_path = os.path.join(self.root, d)
            files_list = os.listdir(files_path)
            for fn in files_list:
                #print(d, fn)
                if ".mat" not in fn:
                    continue
                file_path = os.path.join(files_path, fn)
                mat_data = scipy.io.loadmat(file_path, verify_compressed_data_integrity=False)
                key = fn.split(".")[0]
                data_array = mat_data[key]

                current1 = data_array[0,0]['Y'][0,1]["Data"]
                current2 = data_array[0,0]['Y'][0,2]["Data"]
                vibiration = data_array[0,0]['Y'][0,6]["Data"]

                for k in self.measure_conditions:
                    if k in key:
                        condition_key=k
                        break
                self.data[d][condition_key]["current1"].append(current1)
                self.data[d][condition_key]["current2"].append(current2)
                self.data[d][condition_key]["vibration"].append(vibiration)

    def split_data_window(self):

        for fn in self.class_names:
            for c in self.measure_conditions:
                currents1 = self.data[fn][c]["current1"]
                currents2 = self.data[fn][c]["current2"]
                vibration = self.data[fn][c]["vibration"]

                new_current1 = self.split_into_windows(currents1)
                new_current2 = self.split_into_windows(currents2)
                new_vibration = self.split_into_windows(vibration)

                self.data[fn][c]["current1"] = new_current1
                self.data[fn][c]["current2"] = new_current2
                self.data[fn][c]["vibration"] = new_vibration


    def split_into_windows(self, list_of_seqs):

        new_list_of_seqs = []
        for seq in list_of_seqs:
            #seq = np.squeeze(seq)
            len_seq = seq.shape[-1]
            for i in range(0, len_seq, self.step):
                if i + self.win_len > len_seq:
                    break
                new_list_of_seqs.append(seq[:, i:i+self.win_len])

        return new_list_of_seqs


    def __getitem__(self, index):

        seq = self.output_seqs[index]
        label = self.output_labels[index]

        if self.transform is not None:
            seq = self.transform(seq)

        if self.target_transform is not None:
            label = self.target_transform(label)

        if self.labels_dict is not None:
            label = self.labels_dict[str(label)]

        return seq, label

    def __len__(self):

        return len(self.output_seqs)



class PHM_machine(data.Dataset):
    
    def __init__(self, root="../datasets/", train=True, transform=None, target_transform=None,
                 split_mode="window", win_len=0, step=100, classes=list(range(14)),
                 seperate_conditions="all",  signal_name="vibration", labels_dict=None):
        
        self.root = os.path.join(root, "phm09")
        self.train = train
        
        self.class_names = ['helical 1', 'helical 2', 'helical 3', 'helical 4', 
                            'helical 5', 'helical 6', 'spur 1', 'spur 2', 
                            'spur 3', 'spur 4', 'spur 5', 'spur 6', 
                            'spur 7', 'spur 8']
        self.measure_conditions = ['30Hz_High', '30Hz_Low', '35Hz_High', '35Hz_Low', 
                                   '40Hz_High', '40Hz_Low', '45Hz_High', '45Hz_Low', 
                                   '50Hz_High', '50Hz_Low']
        self.class_dict = {n: i for i, n in enumerate(self.class_names)}
        self.data = {n: {"30Hz_High": {"in_vibration": [], "out_vibration": [], "tachometer": [], "label": i},
                         "30Hz_Low": {"in_vibration": [], "out_vibration": [], "tachometer": [], "label": i},
                         "35Hz_High": {"in_vibration": [], "out_vibration": [], "tachometer": [], "label": i},
                         "35Hz_Low": {"in_vibration": [], "out_vibration": [], "tachometer": [], "label": i},
                         "40Hz_High": {"in_vibration": [], "out_vibration": [], "tachometer": [], "label": i},
                         "40Hz_Low": {"in_vibration": [], "out_vibration": [], "tachometer": [], "label": i},
                         "45Hz_High": {"in_vibration": [], "out_vibration": [], "tachometer": [], "label": i},
                         "45Hz_Low": {"in_vibration": [], "out_vibration": [], "tachometer": [], "label": i},
                         "50Hz_High": {"in_vibration": [], "out_vibration": [], "tachometer": [], "label": i},
                         "50Hz_Low": {"in_vibration": [], "out_vibration": [], "tachometer": [], "label": i},}
                     for i, n in enumerate(self.class_names)}
        
        self.transform = transform
        self.target_transform = target_transform
        self.win_len = win_len
        self.step = step
        self.classes = classes
        self.signal_name = signal_name
        self.labels_dict = labels_dict
        
        self.load_data()
        if split_mode == "window":
            self.split_data_window()
            
        self.output_seqs = []
        self.output_labels = []
        for class_name, class_index in self.class_dict.items():
            if class_index not in self.classes:
               continue
            class_data = self.data[class_name]
            class_label = self.data[class_name]
            if "all" in seperate_conditions:
                for cn in self.measure_conditions:
                    condition_data = class_data[cn][self.signal_name]
                    condition_label = class_label[cn]["label"]
                    self.output_seqs.extend(condition_data)
                    self.output_labels.extend([condition_label] * len(condition_data))
            else:
                # extract the required data into class_data and class_label (1D list)
                class_data = class_data[seperate_conditions][self.signal_name]
                class_label = class_label[seperate_conditions]["label"]
                self.output_seqs.extend(class_data)
                self.output_labels.extend([class_label] * len(class_data))
        
    
    def load_data(self):
        
        for condition in self.measure_conditions:
            if self.train:
                data_path = os.path.join(self.root, condition, "train")
            else:
                data_path = os.path.join(self.root, condition, "test")
            
            file_list = sorted(os.listdir(data_path))
            for fn in file_list:
                file_name, channel = fn.split("-")
                class_name = file_name.split("_")[0]
                file_path = os.path.join(data_path, fn)
                with open(file_path, "rb") as f:
                    ts = pickle.load(f)
                
                self.data[class_name][condition][channel].append(ts)
                
                
    def split_data_window(self):

        for fn in self.class_names:
            for c in self.measure_conditions:
                in_vibration = self.data[fn][c]["in_vibration"]
                out_vibration = self.data[fn][c]["out_vibration"]
                tachometer = self.data[fn][c]["tachometer"]

                new_in_vibration = self.split_into_windows(in_vibration)
                new_out_vibration = self.split_into_windows(out_vibration)
                new_tachometer = self.split_into_windows(tachometer)

                self.data[fn][c]["in_vibration"] = new_in_vibration
                self.data[fn][c]["out_vibration"] = new_out_vibration
                self.data[fn][c]["tachometer"] = new_tachometer
    
    def split_into_windows(self, list_of_seqs):

        new_list_of_seqs = []
        for seq in list_of_seqs:
            #seq = np.squeeze(seq)
            len_seq = seq.shape[-1]
            if seq.ndim == 1:
                seq = np.expand_dims(seq, axis=0)
            for i in range(0, len_seq, self.step):
                if i + self.win_len > len_seq:
                    break
                new_list_of_seqs.append(seq[:, i:i+self.win_len])

        return new_list_of_seqs
    
    
    def __getitem__(self, index):

        seq = self.output_seqs[index]
        label = self.output_labels[index]

        if self.transform is not None:
            seq = self.transform(seq)

        if self.target_transform is not None:
            label = self.target_transform(label)

        if self.labels_dict is not None:
            label = self.labels_dict[str(label)]

        return seq, label

    def __len__(self):

        return len(self.output_seqs)
                    


class BearingContrastiveViews:
    def __init__(
        self,
        crop_length=4096,
        mode="scale_noise",
        gain_range=(0.9, 1.1),
        snr_db_range=(25.0, 35.0),
        gain_prob=0.5,
        noise_prob=0.5,
    ):

        self.crop_length = crop_length
        self.mode = mode
        self.gain_range = gain_range
        self.snr_db_range = snr_db_range
        self.gain_prob = gain_prob
        self.noise_prob = noise_prob

    def _make_view(self, x):

        if "crop" in self.mode:
            max_start = x.shape[-1] - self.crop_length
            start = torch.randint(max_start + 1, ()).item()
            view = x[:, start : start + self.crop_length].clone()

        if "scale" in self.mode:
            view = x.clone()
            gain = view.new_empty(()).uniform_(*self.gain_range)
            view = view * gain

        if "noise" in self.mode:
            view = x.clone()
            snr_db = view.new_empty(()).uniform_(*self.snr_db_range)
            centered = view - view.mean(dim=-1, keepdim=True)
            rms = centered.square().mean(dim=-1, keepdim=True).sqrt()
            noise_std = rms * 10.0 ** (-snr_db / 20.0)
            view = view + torch.randn_like(view) * noise_std

        if "none" in self.mode:
            view = x.clone()

        return view

    def __call__(self, x):

        x = torch.from_numpy(x)
        x = x.to(dtype=torch.float32)
        x1 = self._make_view(x)
        x2 = self._make_view(x)

        return x1, x2


if __name__ == "__main__":
    
    root_path = "../datasets/"
    train = False
    split_mode = "window"
    win_len = 4096
    step = 100
    classes = list(range(14))

    phm_ds = PHM_machine(root=root_path, train=train, transform=None, target_transform=None,
                         split_mode="window", win_len=win_len, step=step, classes=classes,
                         seperate_conditions="30Hz_High", signal_name="in_vibration", labels_dict=None)
    print(len(phm_ds))


