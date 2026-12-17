import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader


class TransformerReturnDataset(Dataset):

    def __init__(
        self,
        feature_matrix,
        sample_index,
        lookback=60,
        input_dim=52
    ):

        self.features = feature_matrix
        self.lookback = int(lookback)
        self.input_dim = int(input_dim)

        self.starts = sample_index[
            "sequence_start_row"
        ].to_numpy(dtype=np.int32, copy=True)

        self.ends = sample_index[
            "sequence_end_row"
        ].to_numpy(dtype=np.int32, copy=True)

        self.targets = sample_index[
            "forward_return_20d"
        ].to_numpy(
            dtype=np.float32,
            copy=True
        ).reshape(-1, 1)

        self.sample_ids = sample_index[
            "sample_id"
        ].to_numpy(dtype=np.int64, copy=True)

        assert self.features.ndim == 2
        assert self.features.shape[1] == self.input_dim

        assert len(self.starts) == len(self.ends)
        assert len(self.starts) == len(self.targets)
        assert len(self.starts) == len(self.sample_ids)

        assert (self.starts >= 0).all()
        assert (self.ends < len(self.features)).all()

        assert (
            self.ends - self.starts + 1
            == self.lookback
        ).all()

        assert np.isfinite(self.targets).all()

    def __len__(self):

        return len(self.starts)

    def __getitem__(self, idx):

        idx = int(idx)

        start = int(self.starts[idx])
        end = int(self.ends[idx])

        x = np.array(
            self.features[start:end + 1],
            dtype=np.float32,
            copy=True,
            order="C"
        )

        y = self.targets[idx].copy()
        sample_id = int(self.sample_ids[idx])

        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            sample_id
        )


class TransformerInferenceDataset(Dataset):

    def __init__(
        self,
        feature_matrix,
        sample_index,
        lookback=60,
        input_dim=52
    ):

        self.features = feature_matrix
        self.lookback = int(lookback)
        self.input_dim = int(input_dim)

        self.starts = sample_index[
            "sequence_start_row"
        ].to_numpy(dtype=np.int32, copy=True)

        self.ends = sample_index[
            "sequence_end_row"
        ].to_numpy(dtype=np.int32, copy=True)

        self.inference_ids = sample_index[
            "inference_id"
        ].to_numpy(dtype=np.int64, copy=True)

        assert self.features.ndim == 2
        assert self.features.shape[1] == self.input_dim

        assert len(self.starts) == len(self.ends)
        assert len(self.starts) == len(self.inference_ids)

        assert (self.starts >= 0).all()
        assert (self.ends < len(self.features)).all()

        assert (
            self.ends - self.starts + 1
            == self.lookback
        ).all()

    def __len__(self):

        return len(self.starts)

    def __getitem__(self, idx):

        idx = int(idx)

        start = int(self.starts[idx])
        end = int(self.ends[idx])

        x = np.array(
            self.features[start:end + 1],
            dtype=np.float32,
            copy=True,
            order="C"
        )

        inference_id = int(self.inference_ids[idx])

        return (
            torch.from_numpy(x),
            inference_id
        )


def create_dataloader_63(
    dataset,
    batch_size=256,
    shuffle=False,
    seed=42,
    num_workers=0,
    pin_memory=False
):

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator
    )
