"""Deterministic, resumable distributed batch streams (DistributedSampler per epoch) and microbatch splitting."""
from itertools import islice
import torch
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler


class RemainingBatches:
    def __init__(self, sampler, batch_size, offset):
        self.batches = BatchSampler(sampler, batch_size, drop_last=True)
        self.offset = offset

    def __iter__(self):
        return islice(iter(self.batches), self.offset, None)

    def __len__(self):
        return len(self.batches) - self.offset


class BatchStream:
    def __init__(self, data, batch_size, world, rank, seed, workers, collate):
        self.data, self.batch_size = data, batch_size
        self.world, self.rank, self.seed, self.workers, self.collate = world, rank, seed, workers, collate
        self.epoch, self.consumed, self.iterator = 0, 0, None
        assert len(data) // world >= batch_size > 0

    def state_dict(self):
        return {'epoch': self.epoch, 'consumed': self.consumed,
                'batch_size': self.batch_size, 'world': self.world, 'seed': self.seed}

    def load_state_dict(self, state):
        assert all(state[k] == getattr(self, k) for k in ['batch_size', 'world', 'seed'])
        self.epoch, self.consumed, self.iterator = state['epoch'], state['consumed'], None

    def __next__(self):
        while True:
            if self.iterator is None:
                sampler = DistributedSampler(self.data, self.world, self.rank, shuffle=True, seed=self.seed, drop_last=False)
                sampler.set_epoch(self.epoch)
                batches = RemainingBatches(sampler, self.batch_size, self.consumed)
                loader = DataLoader(self.data, batch_sampler=batches, num_workers=self.workers,
                                    collate_fn=self.collate,
                                    **({'multiprocessing_context': 'spawn'} if self.workers else {}))
                self.iterator = iter(loader)
            try:
                value = next(self.iterator)
            except StopIteration:
                self.epoch += 1
                self.consumed, self.iterator = 0, None
                continue
            self.consumed += 1
            return value


def split_batch(batch, size):
    length = len(batch['sid'])
    for start in range(0, length, size):
        yield {key: value[start:start + size] for key, value in batch.items()}
