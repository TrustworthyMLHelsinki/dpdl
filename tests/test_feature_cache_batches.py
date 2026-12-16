import datasets
import pytest
import torch

from dpdl.datamodules import ImageDataModule


class TestEncoder(torch.nn.Linear):
    __test__ = False

    def forward_features(self, x):
        assert len(x) <= 2
        return x * self.weight.detach().flatten()


@pytest.mark.parametrize('cache_transforms', [False, True])
def test_cached_features_respect_batch_size_and_apply_transform_once(monkeypatch, cache_transforms):
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    monkeypatch.setattr(torch.distributed, 'barrier', lambda: None)
    monkeypatch.setattr(ImageDataModule, '_load_datasets', lambda self: None)
    dm = ImageDataModule(physical_batch_size=2, batch_size=0, device=torch.device('cpu'),
                         cache_transforms=cache_transforms, num_workers=0, image_field='image')
    dm.transforms = lambda image: image + 5.0
    values = torch.arange(5, dtype=torch.float32)[:, None]
    processed = dm.transforms(values) if cache_transforms else values
    records = datasets.Dataset.from_dict({'image': processed.tolist(), 'label': list(range(5))})
    dm.train_dataset = dm.val_dataset = dm.test_dataset = records
    encoder = TestEncoder(1, 1, bias=False)
    with torch.no_grad():
        encoder.weight.fill_(2.0)
    dm.cache_features(encoder)
    for split in (dm.train_dataset, dm.val_dataset, dm.test_dataset):
        assert set(split.column_names) == {'features', 'label'}
        assert torch.equal(split[:]['label'], torch.arange(5))
        torch.testing.assert_close(split[:]['features'], 2 * (values + 5))
