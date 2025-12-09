import torch

from torch.utils.data import Dataset, DataLoader
import os
import pandas as pd
from collections import defaultdict
import numpy as np
from torch.nn.utils.rnn import pad_sequence
import pickle


class KuaiDataset(Dataset):
    def __init__(self, root_dir, split="train"):
        self.root_dir = root_dir
        self.split = split  # 'train', 'val', or 'test'
        self.data = self._load_and_process_data()

    def convert_list_values_to_tensor(self, data):
        list_columns = data.columns[data.applymap(lambda x: isinstance(x, list)).any()]
        for idx, row in data.iterrows():
            for col in list_columns:
                old_value = data.at[idx, col]
                data.at[idx, col] = np.array(old_value)
        return data

    def split_samples(self, data):
        if self.split == "train":
            train_data = data[(data["date"] >= 20220408) & (data["date"] <= 20220428)]
            return train_data
        elif self.split == "val":
            val_data = data[(data["date"] >= 20220429) & (data["date"] <= 20220501)]
            return val_data
        else:
            test_data = data[(data["date"] >= 20220502) & (data["date"] <= 20220508)]
            return test_data

    def _load_and_process_data(self):
        # Load main interaction log
        # log_file = "log_random_4_22_to_5_08_27k.csv"
        session_file = "session_samples_clean_intent.pkl"

        session_path = os.path.join(self.root_dir, session_file)
        if os.path.exists(session_path):
            print(f"{self.split}_session路径存在")
            data = pd.read_pickle(session_path)
            data = data[data["history_len"] == 50]
            split_data = self.split_samples(data)
            return split_data
        else:
            print("session路径不存在,处理原始数据：")

        log_file = "log_standard_4_08_to_5_08_1k_pxtr_new.pkl"
        log_path = os.path.join(self.root_dir, log_file)
        data = pd.read_pickle(log_path)
        # Load feature files
        user_features = pd.read_pickle(
            os.path.join(self.root_dir, "user_features_1k.pkl")
        )
        video_basic = pd.read_pickle(
            os.path.join(self.root_dir, "video_features_basic_1k.pkl")
        )
        # video_stat1 = pd.read_csv(
        #     os.path.join(self.root_dir, "video_features_statistic_27k_part1.csv")
        # )
        # video_stat2 = pd.read_csv(
        #     os.path.join(self.root_dir, "video_features_statistic_27k_part2.csv")
        # )
        # video_stat3 = pd.read_csv(
        #     os.path.join(self.root_dir, "video_features_statistic_27k_part3.csv")
        # )
        # video_stat = pd.concat([video_stat1, video_stat2, video_stat3])
        video_stat = pd.read_pickle(
            os.path.join(self.root_dir, "video_features_statistic_1k.pkl")
        )
        video_basic["tag"] = video_basic["tag"].apply(
            lambda x: int(str(x).split(",")[0]) if pd.notnull(x) else -1
        )
        video_basic = video_basic[video_basic["tag"] >= 0]
        # Merge features
        data = data.merge(user_features, on="user_id", how="inner")
        data = data.merge(video_basic, on="video_id", how="inner")
        # data = data.merge(video_stat, on="video_id", how="left")
        data = data.sort_values(by=["user_id", "time_ms"])
        # 向量化判断 click
        data["is_click"] = (
            (
                (data["duration_ms"] <= 7000)
                & (data["play_time_ms"] >= data["duration_ms"])
            )
            | ((data["duration_ms"] > 7000) & (data["play_time_ms"] > 7000))
        ).astype(int)

        # 向量化判断 long_view
        data["long_view"] = (
            (
                (data["duration_ms"] <= 18000)
                & (data["play_time_ms"] >= data["duration_ms"])
            )
            | ((data["duration_ms"] > 18000) & (data["play_time_ms"] > 18000))
        ).astype(int)

        # Group into sessions by 30-minute gap
        sessions = []
        session_id = 0
        label = [
            "is_click",
            "is_like",
            "is_follow",
            "is_comment",
            "is_forward",
            "long_view",
        ]
        pxtr = [
            "pred_is_click",
            "pred_is_like",
            "pred_is_follow",
            "pred_is_comment",
            "pred_is_forward",
            "pred_long_view",
        ]
        for user_id, group in data.groupby("user_id"):
            group = group.sort_values(by="time_ms")
            last_time = None
            current_session = []

            for _, row in group.iterrows():
                if last_time is None or row["time_ms"] - last_time > 60 * 60 * 1000:
                    if current_session:
                        sessions.append((user_id, session_id, current_session))
                        session_id += 1
                    current_session = []
                current_session.append(row)
                last_time = row["time_ms"]
            if current_session:
                sessions.append((user_id, session_id, current_session))

        # Construct session-level samples
        session_samples = []
        user_history_id = defaultdict(list)
        user_history_class = defaultdict(list)
        user_history_behavior = defaultdict(list)
        for user_id, sid, session in sessions:
            if not session:
                continue

            session_df = pd.DataFrame([s.to_dict() for s in session])
            session_item_ids = session_df["video_id"].tolist()
            session_item_class = session_df["tag"].tolist()
            label_num = session_df[label].sum().sum()
            label_click_num = session_df["is_click"].sum()
            if (
                len(session) < 50
                or len(session) > 100
                or label_num == 0
                or label_click_num == 0
            ):
                for vid, vclass, row in zip(
                    session_item_ids, session_item_class, session
                ):
                    for idx, behavior in enumerate(label):
                        if row[behavior] == 1:
                            user_history_id[user_id].append(vid)
                            user_history_class[user_id].append(vclass)
                            user_history_behavior[user_id].append(idx)
                            # user_history[user_id][behavior].append(
                            #     (vid, vclass, row["time_ms"])
                            # )
                continue
            labels = session_df[label].values.tolist()  # shape [session_len, 6]
            pxtrs = session_df[pxtr].values.tolist()  # shape [session_len, 6]
            first_time = session_df["time_ms"].iloc[0]
            date = session_df["date"].iloc[0]
            end_time = session_df["time_ms"].iloc[-1]
            # others_feature = session_df.iloc[0].to_dict()
            # history = {}
            # for behavior in label:
            #     history[behavior] = user_history[user_id][behavior][-30:]

            session_sample = {
                "u_id": user_id,
                "date": date,
                "start_time_ms": first_time,
                "end_time_ms": end_time,
                "session_id": sid,
                "session_len": len(session),
                "label": labels,
                "pxtr": pxtrs,
                "session_item_class": session_item_class,
                "session_item_id": session_item_ids,
                "history_len": len(user_history_id[user_id][-50:]),
            }

            # 添加每种行为的历史 item_id 和 item_class
            session_sample[f"his_item_id"] = user_history_id[user_id][-50:]
            session_sample[f"his_item_class"] = user_history_class[user_id][-50:]
            session_sample[f"his_item_behavior"] = user_history_behavior[user_id][-50:]

            session_samples.append(session_sample)

            for vid, vclass, row in zip(session_item_ids, session_item_class, session):
                for idx, behavior in enumerate(label):
                    if row[behavior] == 1:
                        user_history_id[user_id].append(vid)
                        user_history_class[user_id].append(vclass)
                        user_history_behavior[user_id].append(idx)
        # return session_samples
        data = pd.DataFrame(session_samples)
        numpy_samples = self.convert_list_values_to_tensor(data)
        numpy_samples.to_pickle(session_path)
        split_data = self.split_samples(numpy_samples)
        return split_data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # import pdb
        # pdb.set_trace()
        # return self.data.iloc[idx]
        row = self.data.iloc[idx]

        # 创建一个新的字典存放转换后的字段
        sample = {}

        for col in self.data.columns:
            val = row[col]

            # 根据val的类型选择转换方式

            if isinstance(val, (list, np.ndarray)):
                # 把 list 转为 tensor，默认 float32，你也可以根据需要修改dtype
                if len(val) == 0:
                    sample[col] = torch.tensor(val, dtype=torch.int64)
                else:
                    sample[col] = torch.tensor(val)
            elif isinstance(val, dict):
                # 如果是字典，可以直接保留，或者根据需求做进一步处理
                sample[col] = val
            elif isinstance(val, (int, float, np.int64)):
                # 直接保留数字或者转 tensor（可选）
                # sample[col] = torch.tensor(val, dtype=torch.int64)
                sample[col] = int(val)
            elif isinstance(val, str):
                # 字符串直接保留（模型输入中如果用，后续需要处理编码）
                sample[col] = val
            else:
                # 其他情况直接保留，或者根据需要扩展
                sample[col] = val
        return sample

class TenrecDataset(Dataset):
    def __init__(self, root_dir, split="train"):
        self.root_dir = root_dir
        self.split = split  # 'train', 'val', or 'test'
        self.data = self._load_and_process_data()

    def convert_list_values_to_tensor(self, data):
        list_columns = data.columns[data.applymap(lambda x: isinstance(x, list)).any()]
        for idx, row in data.iterrows():
            for col in list_columns:
                old_value = data.at[idx, col]
                data.at[idx, col] = np.array(old_value)
        return data

    def split_samples(self, data):
        if self.split == "train":
            train_data = data[(data["date"] >= 0) & (data["date"] <= 120)]
            return train_data
        elif self.split == "val":
            val_data = data[(data["date"] > 120) & (data["date"] <= 150)]
            return val_data
        else:
            test_data = data[(data["date"] >= 150)]
            return test_data

    def _load_and_process_data(self):
        # Load main interaction log
        # log_file = "log_random_4_22_to_5_08_27k.csv"
        session_file = "QK-video-50k-session-new.pkl"

        session_path = os.path.join(self.root_dir, session_file)
        if os.path.exists(session_path):
            print(f"{self.split}_session路径存在")
            data = pd.read_pickle(session_path)
            data = data[data["history_len"] == 20]
            split_data = self.split_samples(data)
            return split_data
        else:
            print("session路径不存在,处理原始数据：")

        
        log_file = "QK-video-50k-pxtr.pkl"
        log_path = os.path.join(self.root_dir, log_file)
        data = pd.read_pickle(log_path)

        # Group into sessions by 30-minute gap
        sessions = []
        session_id = 0
        label = [
            "click",
            "follow",
            "like",
            "share",
        ]
        pxtr = [
            "pred_click",
            "pred_follow",
            "pred_like",
            "pred_share",
        ]

        # 为每个用户的行为记录打上顺序编号
        data["global_index"] = data.groupby("user_id").cumcount()

        # 初始化存储列表
        sessions = []
        session_id_counter = 0

        # 每个 session 最多行为条数
        session_max_len = 30

        # 遍历每个用户分组
        for user_id, group in data.groupby("user_id"):
            group = group.sort_values(by="global_index").reset_index(drop=True)
            num_records = len(group)

            for i in range(0, num_records, session_max_len):
                current_session = group.iloc[i:i+session_max_len].copy()
                current_session["session_id"] = session_id_counter
                current_session["index_in_session"] = range(len(current_session))
                sessions.append((user_id, session_id_counter, current_session))
                session_id_counter += 1
        '''
        sessions = pickle.load(open("sessions_list.pkl", "rb"))
        label = [
            "click",
            "follow",
            "like",
            "share",
        ]
        pxtr = [
            "pred_click",
            "pred_follow",
            "pred_like",
            "pred_share",
        ]
        '''
        session_samples = []
    
        user_history_id = defaultdict(list)
        user_history_class = defaultdict(list)
        user_history_behavior = defaultdict(list)
        for user_id, sid, session in sessions:
            if session.empty:
                continue
            session_df = pd.DataFrame(session) 
            session_item_ids = session_df["item_id"].tolist()
            session_item_class = session_df["video_category"].tolist()
            label_num = session_df[label].sum().sum()
            label_click_num = session_df["click"].sum()
            if (
                len(session) < 30
                or label_num == 0
                or label_click_num == 0
            ):
                for vid, vclass, row in zip(session_item_ids, session_item_class, session.itertuples(index=False)):
                    for idx, behavior in enumerate(label):
                        if getattr(row, behavior) == 1:
                            user_history_id[user_id].append(vid)
                            user_history_class[user_id].append(vclass)
                            user_history_behavior[user_id].append(idx)
                            # user_history[user_id][behavior].append(
                            #     (vid, vclass, row["time_ms"])
                            # )
                continue
            labels = session_df[label].values.tolist()  # shape [session_len, 6]
            pxtrs = session_df[pxtr].values.tolist()  # shape [session_len, 6]
            first_time = session_df["global_index"].iloc[0]
            date = session_df["global_index"].iloc[0]
            end_time = session_df["global_index"].iloc[-1]
            # others_feature = session_df.iloc[0].to_dict()
            # history = {}
            # for behavior in label:
            #     history[behavior] = user_history[user_id][behavior][-30:]

            session_sample = {
                "u_id": user_id,
                "date": date,
                "start_time_ms": first_time,
                "end_time_ms": end_time,
                "session_id": sid,
                "session_len": len(session),
                "label": labels,
                "pxtr": pxtrs,
                "session_item_class": session_item_class,
                "session_item_id": session_item_ids,
                "history_len": len(user_history_id[user_id][-50:]),
            }

            # 添加每种行为的历史 item_id 和 item_class
            session_sample[f"his_item_id"] = user_history_id[user_id][-50:]
            session_sample[f"his_item_class"] = user_history_class[user_id][-50:]
            session_sample[f"his_item_behavior"] = user_history_behavior[user_id][-50:]

            session_samples.append(session_sample)

            for vid, vclass, row in zip(session_item_ids, session_item_class, session.itertuples(index=False)):
                for idx, behavior in enumerate(label):
                    if getattr(row, behavior) == 1:
                        user_history_id[user_id].append(vid)
                        user_history_class[user_id].append(vclass)
                        user_history_behavior[user_id].append(idx)
        # return session_samples
        data = pd.DataFrame(session_samples)
        numpy_samples = self.convert_list_values_to_tensor(data)
        numpy_samples.to_pickle(session_path)
        split_data = self.split_samples(numpy_samples)
        return split_data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # import pdb
        # pdb.set_trace()
        # return self.data.iloc[idx]
        row = self.data.iloc[idx]

        # 创建一个新的字典存放转换后的字段
        sample = {}

        for col in self.data.columns:
            val = row[col]

            # 根据val的类型选择转换方式

            if isinstance(val, (list, np.ndarray)):
                # 把 list 转为 tensor，默认 float32，你也可以根据需要修改dtype
                if len(val) == 0:
                    sample[col] = torch.tensor(val, dtype=torch.int64)
                else:
                    sample[col] = torch.tensor(val)
            elif isinstance(val, dict):
                # 如果是字典，可以直接保留，或者根据需求做进一步处理
                sample[col] = val
            elif isinstance(val, (int, float, np.int64)):
                # 直接保留数字或者转 tensor（可选）
                # sample[col] = torch.tensor(val, dtype=torch.int64)
                sample[col] = int(val)
            elif isinstance(val, str):
                # 字符串直接保留（模型输入中如果用，后续需要处理编码）
                sample[col] = val
            else:
                # 其他情况直接保留，或者根据需要扩展
                sample[col] = val
        return sample


def custom_collate_fn(batch):
    batch_size = len(batch)
    collated = {}

    # 获取所有的 key
    keys = batch[0].keys()

    for key in keys:
        values = [item[key] for item in batch]

        # 如果是 Tensor
        if isinstance(values[0], torch.Tensor):
            # 标量 tensor，直接堆叠
            if values[0].dim() == 0:
                collated[key] = torch.stack(values)

            # 1D tensor -> [session_len]
            elif values[0].dim() == 1:
                collated[key] = pad_sequence(values, batch_first=True, padding_value=0)

            # 2D tensor -> [session_len, c]
            elif values[0].dim() == 2:
                # pad_sequence 只能处理一层嵌套，所以我们按行 padding 再堆叠
                max_len = max(v.size(0) for v in values)
                padded = []
                for v in values:
                    pad_len = max_len - v.size(0)
                    if pad_len > 0:
                        padding = torch.zeros(
                            pad_len, v.size(1), dtype=v.dtype, device=v.device
                        )
                        v = torch.cat([v, padding], dim=0)
                    padded.append(v)
                collated[key] = torch.stack(padded)

            else:
                raise ValueError(
                    f"Unexpected tensor shape for key '{key}': {values[0].shape}"
                )

        # 如果有dict
        elif isinstance(values[0], dict):
            # 假设所有 dict 的 key 顺序一致
            dict_keys = list(values[0].keys())
            tensor_list = []
            for d in values:
                tensor_list.append(
                    torch.tensor([d[k] for k in dict_keys], dtype=torch.int64)
                )
            collated[key] = torch.stack(tensor_list)  # shape [batch, c]

        # 如果是字符串
        elif isinstance(values[0], str):
            collated[key] = values  # 组成字符串 list

        # 如果是标量（int, float 等）
        elif isinstance(values[0], (int, float)):
            collated[key] = torch.tensor(values)

        else:
            # 如果还有别的类型（比如 list），这里你可以自定义处理方式
            collated[key] = values  # 默认返回 list，不处理
    return collated


def get_dataloader(dataset_name, root_dir, batch_size=512):
    if dataset_name == "Kuairand":
        train_dataset = KuaiDataset(root_dir, "trian")
        val_dataset = KuaiDataset(root_dir, "val")
        test_dataset = KuaiDataset(root_dir, "test")
    elif dataset_name == "Tenrec":
        train_dataset = TenrecDataset(root_dir, "train")
        val_dataset = TenrecDataset(root_dir, "val")
        test_dataset = TenrecDataset(root_dir, "test")
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=custom_collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn
    )

    return train_loader, val_loader, test_loader
